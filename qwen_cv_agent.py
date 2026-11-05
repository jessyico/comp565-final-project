"""Stage 3 agent: Qwen chooses MoEPRS experiments and Python fits them with 3-fold CV."""
import argparse, json, re, time
from pathlib import Path

from harness import Dataset
from stage2_baselines import load_experts
from cv_tools import TrainingCVEvaluator

SYSTEM_PROMPT = """You are refining a mixture-of-experts polygenic risk model (MoEPRS).
Five source PRS are fixed experts. A softmax gate on genetic PCs mixes them per person.
Age, sex and PCs are global covariates. You cannot change any of these rules.

You can change four settings:
- n_pc (2, 3, 5, 10) and l2_gate (0.001, 0.01, 0.1, 1.0): how flexible the gate is.
- gate ("linear" or "quadratic"): quadratic lets gate weights curve across PC space.
- expert ("linear" or "power"): power applies sign(S)*|S|^1.5 to each expert score.
Stage 2 is n_pc=10, l2_gate=0.01, linear, linear.

How to read the evidence (all values are out-of-fold on the training split):
- paired_mse_gain > 0 means better than Stage 2. Divide by conditional_gain_se:
  |ratio| < 2 is noise. That SE is optimistic, so be cautious even above 2.
- prs_x_pc_interaction_p < 0.05 suggests the gate weights experts wrongly across ancestry.
- |link_curvature_z| > 2, or a U/arch shape in resid_mean_by_genetic_quintile larger than
  about 2 x resid_quintile_noise_se, suggests a curved genetic link.
- gain_by_pc1_tercile shows who gains or loses; a loss in any tercile matters.
- residual_pc1_correlation is near zero by construction; do not use it as evidence.

Procedure:
1. Read the Stage 2 diagnostics. Decide which part of the model, if any, looks wrong.
2. Call evaluate_candidate with a mechanism and a predicted change BEFORE seeing results.
3. Compare the result with your prediction. Say whether it was confirmed. Choose next step.
4. Never repeat a configuration; repeats give no new information. Stage 2 is already evaluated.
   If no candidate's gain exceeds 2 x its SE after 4 or 5 tries, select Stage 2.
5. Finish with select_candidate. Keeping Stage 2 is a valid, often correct, choice.
You have at most {budget} evaluations including Stage 2. No test labels are available.
Before each tool call, write one or two sentences of reasoning."""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('data')
    ap.add_argument('--replicate', type=int, default=0)
    ap.add_argument('--scores')
    ap.add_argument('--model', default='qwen3:8b')
    ap.add_argument('--budget', type=int, default=12)
    ap.add_argument('--max-turns', type=int, default=30)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    ev = TrainingCVEvaluator(load_experts(Dataset(a.data, a.replicate), a.scores), budget=a.budget)
    state = {'selected': None, 'tool_log': [], 'repeats': 0}

    def short(rec):
        """The fields the LLM sees (drops bulky/unused ones)."""
        drop = {'config', 'seconds', 'total_fit_attempts', 'residual_genetic_squared_correlation'}
        return {k: v for k, v in rec.items() if k not in drop}

    def cites_real_value(text):
        """True if the text quotes (to its own precision) a number present in the evidence."""
        vals = []
        for r in ev.records.values():
            for v in r.values():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    vals.append(float(v))
                elif isinstance(v, list):
                    vals += [float(x) for x in v]
        for tok in re.findall(r'-?\d*\.\d+', text):
            tol = 10 ** -len(tok.split('.')[1])
            if any(abs(v - float(tok)) <= tol for v in vals):
                return True
        return False

    def evaluate_candidate(n_pc: int, l2_gate: float, gate: str, expert: str,
                           mechanism: str, predicted_change: str) -> str:
        """Fit one permitted MoE configuration with 3-fold CV and compare it with Stage 2.

        Args:
            n_pc: Number of gate PCs. One of 2, 3, 5, 10.
            l2_gate: Gate penalty. One of 0.001, 0.01, 0.1, 1.0.
            gate: Gate family. "linear" or "quadratic".
            expert: Expert family. "linear" or "power".
            mechanism: One sentence naming the model part you suspect and the number behind it, e.g. "link_curvature_z=1.38 hints at a curved link".
            predicted_change: One sentence naming a returned field and its direction, e.g. "link_curvature_z moves toward 0 and paired_mse_gain > 0".
        """
        if len(str(mechanism).strip()) < 20 or len(str(predicted_change).strip()) < 15:
            raise ValueError(f'Too vague. You wrote mechanism="{mechanism}". Write one sentence citing a number, '
                             'e.g. mechanism="link_curvature_z=1.38 hints at a curved link", '
                             'predicted_change="link_curvature_z moves toward 0 and paired_mse_gain > 0".')
        if not cites_real_value(str(mechanism)):
            raise ValueError('The mechanism must quote a number that actually appears in the evidence so far '
                             '(copy it from a returned field). Do not reuse the example number.')
        name = f'pc{int(n_pc)}_l2{float(l2_gate):g}_{gate}_{expert}'
        if name in ev.records:
            state['repeats'] += 1
            if state['repeats'] >= 3:
                raise ValueError('You keep repeating evaluated configurations. Call select_candidate now.')
            return json.dumps({'already_evaluated': True, 'name': name,
                               'note': 'No new information. Choose a different configuration or call select_candidate.',
                               'remaining': ev.budget - ev.used})
        rec = ev.evaluate(n_pc=int(n_pc), l2_gate=float(l2_gate), gate=str(gate),
                          expert=str(expert),
                          reason=f'MECHANISM: {mechanism} | PREDICTION: {predicted_change}')
        return json.dumps(short(rec))

    def get_history() -> str:
        """Return every experiment so far (name, gain, SE, key diagnostics) and the remaining budget."""
        h = ev.history()
        rows = [{k: r.get(k) for k in ('name', 'ok', 'paired_mse_gain', 'conditional_gain_se',
                                         'prs_x_pc_interaction_p', 'link_curvature_z', 'error')}
                for r in h['experiments']]
        return json.dumps({'experiments': rows, 'remaining': h['remaining']})

    def select_candidate(name: str, reason: str) -> str:
        """Finalize one already evaluated candidate. Ends the search.

        Args:
            name: Name of an evaluated candidate, e.g. pc10_l20.01_linear_linear for Stage 2.
            reason: Evidence for this choice, including gain divided by its SE.
        """
        if ev.used < 3:
            raise ValueError('Test at least two candidates besides Stage 2 before selecting.')
        if name not in ev.predictions:
            raise ValueError(f'{name} was not successfully evaluated. Use get_history.')
        if name != ev.baseline_name and ev.records[name]['paired_mse_gain'] <= 0:
            raise ValueError(f'{name} is worse than Stage 2 out-of-fold (paired_mse_gain <= 0). '
                             'Select Stage 2 or a candidate with a positive gain.')
        state['selected'] = {'name': name, 'reason': reason}
        return json.dumps(state['selected'])

    tools = {f.__name__: f for f in (evaluate_candidate, get_history, select_candidate)}
    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT.format(budget=a.budget)},
        {'role': 'user', 'content': 'Stage 2 baseline evidence:\n' +
         json.dumps(short(ev.records[ev.baseline_name]))},
    ]

    from ollama import Client
    client = Client(host='http://localhost:11434', timeout=600)
    turns = 0
    for turns in range(1, a.max_turns + 1):
        t_call = time.monotonic()
        resp = client.chat(model=a.model, messages=messages, tools=list(tools.values()),
                           think=False, options={'temperature': 0, 'num_predict': 2048})
        msg = resp.message
        messages.append(msg.model_dump(exclude_none=True))
        messages[-1]['_seconds'] = round(time.monotonic() - t_call, 2)
        if msg.content:
            print(f'[turn {turns}] {msg.content}', flush=True)
        for call in msg.tool_calls or []:
            fn, args = call.function.name, dict(call.function.arguments)
            try:
                if fn not in tools:
                    raise ValueError(f'Unknown tool {fn}')
                result = tools[fn](**args)
            except Exception as exc:
                result = json.dumps({'error': str(exc)})
            state['tool_log'].append({'turn': turns, 'tool': fn, 'args': args, 'result': result})
            print(f'  -> {fn}({args})\n     {result[:300]}', flush=True)
            messages.append({'role': 'tool', 'tool_name': fn, 'content': result})
        if state['selected'] or state['repeats'] >= 5:
            break
        if not msg.tool_calls:
            messages.append({'role': 'user', 'content':
                             'Call evaluate_candidate, get_history or select_candidate.'})

    fallback = state['selected'] is None
    chosen = ev.baseline_name if fallback else state['selected']['name']
    result = ev.finalize(chosen, out)  # one validation confirmation; writes predictions
    trace = {'model': a.model, 'options': {'temperature': 0, 'think': False, 'num_predict': 2048},
             'data': a.data, 'replicate': a.replicate, 'scores': a.scores or 'supplied',
             'budget': a.budget, 'max_turns': a.max_turns, 'llm_turns': turns,
             'fallback_used': fallback, 'agent_selection': state['selected'],
             'confirmation': result, 'runtime_seconds': round(time.monotonic() - t0, 1),
             'system_prompt': messages[0]['content'], 'tool_log': state['tool_log'],
             'messages': messages}
    (out / 'trace.json').write_text(json.dumps(trace, indent=2, default=str))
    print('Proposed:', result['proposed'], '| Selected after confirmation:', result['selected'])


if __name__ == '__main__':
    main()