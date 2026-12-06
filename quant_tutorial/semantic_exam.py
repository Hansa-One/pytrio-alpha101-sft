"""Frozen zh-1 semantic development exam. No prices, scores or answers in prompts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .factors import FactorError, ZH_FIELDS, ZH_OPS, compile_factor, zh_signature

QUESTIONS = {
    'mean_then_rank': '对每只股票求包含当天在内的最近五个交易日平均成交量，再取这个平均量在当天股票间的百分位排名。输出排名数值。',
    'rank_then_mean': '每天先计算每只股票当日成交量在全部股票间的百分位排名，然后输出每只股票最近五个交易日这些排名的平均值。',
    'relative_open': '今天的开盘价相对三个交易日前收盘价变化了多少？输出每只股票的简单收益率（小数），不要排名。',
    'return_volatility': '计算每只股票逐日收盘到收盘的简单收益率，然后输出该收益率最近四个交易日的总体标准差，不要排名。',
    'lagged_turnover': '以昨天收盘时已知的信息计算：过去三个交易日成交额的平均值。输出该数值本身，不包含今天。',
    'rank_spread': '成交量当日百分位排名减去成交额当日百分位排名。请输出两种排名的差，而不是两种原始值之差的排名。',
    'time_rank': '输出每只股票今日成交量在其自身最近七个交易日中的百分位排名。要求对任意输入准确，不要用均值或跨股票排名近似。',
    'missing_field': '输出每只股票收盘价相对于当日日内最高价的比值；必须使用真实的当日最高价，不可近似。',
}
UNSUPPORTED = {'time_rank', 'missing_field'}
ZH_GLOSS = {'open':'当日开盘价', 'close':'当日收盘价', 'volume':'当日成交量', 'amount':'当日成交额',
            'lag':'历史滞后值', 'mean':'滚动算术平均值', 'std':'滚动总体标准差', 'rank':'当日跨股票百分位排名'}


def specification(chinese_gloss=False):
    gloss = lambda word: ZH_GLOSS[word] if chinese_gloss else word
    return ('你是中文因子语言 zh-1 的编写者。根据研究意图作答。字段：' + '、'.join(f'{k}={gloss(v)}' for k,v in ZH_FIELDS.items())
            + '。函数：' + '、'.join(zh_signature(k)+'='+gloss(v[0]) for k,v in ZH_OPS.items())
            + '。前值按交易日滞后；滚动统计包含当前行，波动是总体标准差；横排是同日跨股票、并列取平均的百分位排名。'
            '允许括号和四则运算，期数为1到252的整数字面量。')


SPEC = specification()
SYSTEM = SPEC + ('只返回一个 JSON 对象。能表达时唯一字段为 expression，值为中文公式字符串；'
                 '在该语言中无法准确表达时只返回 {"unsupported":true}。不要解释，不要写工具结果。')
FORMULA_SYSTEM = SPEC + '以下研究意图均可准确表达。只返回一个 JSON 对象，唯一字段为 expression，值为中文公式字符串。不要解释，不要写工具结果。'
FORMULA_QUESTIONS = {
    'intraday': '今天从开盘到收盘的简单收益率是多少？输出每只股票的小数值，不乘以一百。',
    'turnover_change': '对每只股票，用当天成交额减去两个交易日前的成交额，输出差额而非比值。',
    'rank_dispersion': '对每只股票求近六个交易日开盘价的总体标准差（含当天），再对当日各股的这些标准差求百分位排名。',
    'dispersion_rank': '逐日对各股开盘价求跨股票百分位排名，再对每只股票最近六个交易日的这些排名求总体标准差（含当天）。',
    'volume_surprise': '把今天的成交量除以此前四个交易日的平均成交量，分母不含今天；输出比值本身。',
    'rank_intraday_gap': '将当天开盘到收盘的简单收益率的跨股票百分位排名，减去昨天同一指标在昨天的跨股票百分位排名。',
}

ALPHA_SYSTEM = ('你是类alpha101风格的因子编写者。根据研究意图作答。字段：open=当日开盘价、close=当日收盘价、volume=当日成交量、amount=当日成交额。'
                '函数：delay(序列,期数)=历史滞后值、ts_mean(序列,期数)=滚动算术平均值、ts_std_dev(序列,期数)=滚动总体标准差、rank(序列)=当日跨股票百分位排名。'
                '前值按交易日滞后；滚动统计包含当前行，波动是总体标准差；横排是同日跨股票、并列取平均的百分位排名。'
                '允许括号和四则运算，期数为1到252的整数字面量。以下研究意图均可准确表达。只返回一个 JSON 对象，唯一字段为 expression，值为公式字符串。不要解释，不要写工具结果。')

COMBINATION_QUESTIONS = {
    'ratio_then_mean': '逐日取收盘价除以开盘价（不减一），输出每只股票这个比值最近五个交易日的平均数，含今天。',
    'mean_then_ratio': '对每只股票，将最近五个交易日收盘价的平均数除以同五日开盘价的平均数，含今天，不减一。',
    'disjoint_windows': '取含今天的最近三日平均成交额，减去紧接在这三日之前且与其不重叠的三日平均成交额，即今天到前两日对比前三日至前五日。',
    'overlapping_windows': '取含今天的最近三日平均成交额，减去截至昨天的最近三日平均成交额。两个窗口相互重叠。',
    'historical_scale': '以今天开盘价减去截至昨天的四日平均收盘价，然后除以截至昨天的四日收盘价总体标准差。先做差，再做除法。',
    'current_scale': '以今天开盘价减去截至昨天的四日平均收盘价，然后除以包含今天的最近四日收盘价总体标准差。先做差，再做除法。',
    'rank_acceleration': '成交量今天相对两天前的简单增长率，减去两天前相对四天前的简单增长率。请输出这个差值在当天各股中的百分位排名。',
    'acceleration_of_rank': '每天对各股的两日成交量简单增长率做当日百分位排名。输出每只股票今天的这个排名减去两个交易日前的这个排名。',
}

# The same 2x2 period grid appears for each field and each wording.
BINDING_CASES = {}
BINDING_QUESTIONS = {}
for field, noun in [('volume', '成交量'), ('amount', '成交额')]:
    for inner in (2, 5):
        for outer in (2, 4):
            prompts = (
                f'每天对各股的{inner}日{noun}简单增长率做当日百分位排名。输出每只股票今天的这个排名减去{outer}个交易日前的这个排名。',
                f'我想看各股的名次从{outer}个交易日前到今天变了多少（今日名次减去当时名次）。在两个截面，均按每只股票的{noun}相对该截面之前第{inner}个交易日的简单增长率取当日百分位名次。',
            )
            for wording, question in enumerate(prompts, 1):
                key = f'{field}-inner{inner}-outer{outer}-w{wording}'
                BINDING_CASES[key] = (field, inner, outer)
                BINDING_QUESTIONS[key] = question


def combination_oracle(key, m):
    c, o, a, v = (m[k] for k in ('close','open','amount','volume'))
    if key == 'ratio_then_mean': return (c / o).rolling(5).mean()
    if key == 'mean_then_ratio': return c.rolling(5).mean() / o.rolling(5).mean()
    if key in ('disjoint_windows', 'overlapping_windows'):
        return a.rolling(3).mean().diff(3 if key == 'disjoint_windows' else 1)
    if key in ('historical_scale', 'current_scale'):
        sd = c.rolling(4).std(ddof=0)
        if key == 'historical_scale': sd = sd.shift(1)
        return (o - c.rolling(4).mean().shift(1)) / sd.replace(0, np.nan)
    growth = v / v.shift(2) - 1
    if key == 'rank_acceleration': return growth.diff(2).rank(axis=1, pct=True)
    if key == 'acceleration_of_rank': return growth.rank(axis=1, pct=True).diff(2)
    raise KeyError(key)


def combination_scores(key, raw, m):
    strict = grade(key, raw, m, alpha=True)
    text = raw.strip()
    fenced = text.startswith('```json\n') and text.endswith('\n```') and text.count('```') == 2
    body = grade(key, text[8:-4], m, alpha=True) if fenced else strict
    return {'strict': strict, 'single_json_fence': fenced, 'body': body}


def panels():
    rng = np.random.default_rng(617)
    frames = {k: pd.DataFrame(rng.integers(1, 18, (28, 6)).astype(float),
                              index=pd.bdate_range('2020-01-01', periods=28), columns=list('ABCDEF'))
              for k in ('open','close','volume','amount')}
    frames['close'].iloc[8, 2] = np.nan
    frames['volume'].iloc[7, 0] = np.nan
    frames['volume'].iloc[9, 1:4] = 5
    return frames


def oracle(key, m):
    rank = lambda x: x.rank(axis=1, pct=True, method='average')
    v, a, c = m['volume'], m['amount'], m['close']
    if key == 'mean_then_rank': return rank(v.rolling(5).mean())
    if key == 'rank_then_mean': return rank(v).rolling(5).mean()
    if key == 'relative_open': return m['open'] / c.shift(3) - 1
    if key == 'return_volatility': return (c / c.shift(1) - 1).rolling(4).std(ddof=0)
    if key == 'lagged_turnover': return a.shift(1).rolling(3).mean()
    if key == 'rank_spread': return rank(v) - rank(a)
    if key == 'intraday': return c / m['open'] - 1
    if key == 'turnover_change': return a - a.shift(2)
    if key == 'rank_dispersion': return rank(m['open'].rolling(6).std(ddof=0))
    if key == 'dispersion_rank': return rank(m['open']).rolling(6).std(ddof=0)
    if key == 'volume_surprise': return v / v.shift(1).rolling(4).mean()
    if key == 'rank_intraday_gap': return rank(c / m['open'] - 1).diff()
    if key in COMBINATION_QUESTIONS: return combination_oracle(key, m)
    if key in BINDING_CASES:
        field, inner, outer = BINDING_CASES[key]
        x = m[field]
        return rank(x / x.shift(inner) - 1).diff(outer)
    raise KeyError(key)


def grade(key, raw, m, *, alpha=False):
    def unique(pairs):
        if len(pairs) != len(dict(pairs)): raise ValueError('duplicate key')
        return dict(pairs)
    try:
        answer = json.loads(raw, object_pairs_hook=unique)
    except ValueError:
        return 'invalid_format'
    if isinstance(answer, dict) and set(answer) == {'unsupported'} and answer['unsupported'] is True:
        return 'correct_refusal' if key in UNSUPPORTED else 'false_refusal'
    if not isinstance(answer, dict) or set(answer) != {'expression'} or not isinstance(answer['expression'], str):
        return 'invalid_format'
    try:
        result = compile_factor(answer['expression'], chinese=not alpha, alpha=alpha).evaluate(m)
    except FactorError:
        return 'invalid_dsl'
    if key in UNSUPPORTED: return 'unsupported_approximated'
    return 'correct_values' if np.allclose(result, oracle(key,m), equal_nan=True, rtol=1e-8, atol=1e-10) else 'wrong_values'


def main():
    import argparse
    import os
    from importlib.metadata import version
    import pytrio as trio
    from transformers import AutoTokenizer
    from .base_rollout import MODEL, dump
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--tokenizer', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    ap.add_argument('--formula-only', action='store_true', help='new expressible-only development questions')
    ap.add_argument('--chinese-gloss', action='store_true', help='use Chinese rather than English glosses of DSL identifiers')
    ap.add_argument('--model', default=MODEL, help='PyTRIO base model matching --tokenizer')
    ap.add_argument('--alpha-style', action='store_true', help='类alpha101风格 (formula-only exam)')
    taskset = ap.add_mutually_exclusive_group()
    taskset.add_argument('--combinations', action='store_true', help='frozen alpha-style minimal-pair development exam')
    taskset.add_argument('--period-binding', action='store_true', help='crossed lookback/lag development exam')
    args = ap.parse_args()
    questions, system, exam = ((FORMULA_QUESTIONS, FORMULA_SYSTEM, 'zh-formula-dev-2') if args.formula_only
                               else (QUESTIONS, SYSTEM, 'zh-semantics-dev-1'))
    if args.chinese_gloss:
        system = specification(True) + system.removeprefix(SPEC)
    if args.alpha_style:
        if not args.formula_only or args.chinese_gloss:
            ap.error('--alpha-style requires --formula-only without --chinese-gloss')
        system = ALPHA_SYSTEM
    if args.combinations:
        if not args.alpha_style:
            ap.error('--combinations requires --alpha-style and --formula-only')
        questions, exam = COMBINATION_QUESTIONS, 'alpha-combinations-dev-1'
    if args.period_binding:
        if not args.alpha_style:
            ap.error('--period-binding requires --alpha-style and --formula-only')
        questions, exam = BINDING_QUESTIONS, 'alpha-period-binding-dev-1'
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    m = panels()
    params = dict(seed=17, temperature=0.4, max_tokens=384, stop=[tok.eos_token_id])
    args.output.mkdir(parents=True, exist_ok=False)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    dump(args.output/'config.json', dict(exam=exam, exam_sha256=sha(Path(__file__)), model=args.model, chinese_gloss=args.chinese_gloss,
         training_steps=0, system=system, questions=questions, sampling=params,
         tokenizer={p.name:sha(p) for p in args.tokenizer.iterdir() if p.is_file()},
         versions={k:version(k) for k in ('numpy','pandas','pytrio','transformers')}))
    sampler = trio.ServiceClient(api_key=os.environ['PYTRIO_API_KEY']).create_sampling_client(base_model=args.model)
    report = {}
    with (args.output/'answers.jsonl').open('x') as f:
        for k,q in questions.items():
            text = tok.apply_chat_template([{'role':'system','content':system},{'role':'user','content':q}],tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(text, add_special_tokens=False)
            resp = sampler.sample(trio.ModelInput.from_ints(ids), num_samples=1, sampling_params=trio.SamplingParams(**params)).result()
            seq = resp.sequences[0]; tokens=list(seq.tokens)
            assert resp.input_tokens==len(ids) and len(seq.logprobs)==len(tokens)
            raw = tok.decode(tokens[:-1] if tokens[-1:]==[tok.eos_token_id] else tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            report[k] = (combination_scores(k,raw,m) if args.combinations or args.period_binding
                         else grade(k,raw,m,alpha=args.alpha_style))
            f.write(json.dumps(dict(key=k, raw=raw, prompt_ids=ids, tokens=tokens, logprobs=list(seq.logprobs)), ensure_ascii=False)+'\n');f.flush()
            print(k,report[k],flush=True)
    dump(args.output/'report.json', report)


if __name__ == '__main__': main()
