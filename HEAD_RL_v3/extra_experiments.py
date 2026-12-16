"""
extra_experiments.py — آزمایش‌های تکمیلی برای اصلاحات داوری پایان‌نامه
=====================================================================
  1) مطالعه‌ی فروکاستِ گسترده (۱۲ پیکربندی × چند بذر آموزشی) روی همان
     ۳۵۰ سناریوی یکسانِ ارزیابی (SEED_EVAL = 90_000)
  2) اعتبارسنجیِ تجربیِ کران‌های تحلیلیِ پاداش (پاداش گام و مجموع پاداش قسمت)
  3) آزمون معناداریِ آماریِ جفتی (McNemar برای PDR و Wilcoxon برای تأخیر)

اجرا:
    python extra_experiments.py            # اجرای کامل (چند پردازه‌ی موازی)
    python extra_experiments.py --quick    # اجرای سریع برای تست
    python extra_experiments.py --long     # ۵ پیکربندی اصلی با ۵۰۰۰ قسمت آموزش
خروجی: results/ablation_ext.json , results/reward_bounds.json ,
        figures/fig08_ablation.png , figures/fig12_reward_bounds.png
"""
import os, sys, json, time, random, warnings
import numpy as np
from multiprocessing import Pool
warnings.filterwarnings('ignore')

QUICK = '--quick' in sys.argv
LONG = '--long' in sys.argv          # بودجه‌ی آموزشی کامل (۵۰۰۰ قسمت) برای مؤلفه‌های اصلی
EP_ABL = 300 if QUICK else (5000 if LONG else 1800)
N_EVAL = 60 if QUICK else 350
SEEDS = [11, 22] if QUICK else [11, 22, 33]
SEED_EVAL = 90_000
NV = 80
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')
os.makedirs(RES, exist_ok=True)

PROFILES = ['HEAD-RL', '-Fuzzy', '-Cluster', '-Shaping', '-Adaptive', '-EMA',
            '-Risk', '-LQSReward', '-DistDim', '-Fuzzy-Cluster',
            '-Fuzzy-Cluster-Adaptive', 'DRLIQ']
if LONG:
    PROFILES = ['HEAD-RL', '-Fuzzy', '-Cluster', '-Adaptive', 'DRLIQ']
OUT_RAW = 'ablation_long_raw.json' if LONG else 'ablation_ext_raw.json'


def _run(job):
    prof, seed = job
    import torch
    torch.set_num_threads(1)
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    from train import train_agent
    from baselines import evaluate_policy, make_rl_policy
    t0 = time.time()
    agent, env, hist = train_agent(prof, NV, EP_ABL, verbose=False,
                                   eval_every=EP_ABL + 1)
    r = evaluate_policy(env, make_rl_policy(agent), N_EVAL, SEED_EVAL, agent)
    # ثبت پاداش‌های گامِ سیاستِ آموخته روی سناریوهای ارزیابی (برای کران‌ها)
    step_r, ep_ret = [], []
    agent.epsilon = 0.0
    for i in range(min(N_EVAL, 150)):
        s = env.reset(seed=SEED_EVAL + i); done = False; G = 0.0
        while not done:
            a = agent.select_action(s, max(len(env.current_neighbors), 1))
            s, rr, done, _ = env.step(a); step_r.append(rr); G += rr
        ep_ret.append(G)
    out = {'profile': prof, 'seed': seed,
           'pdr': r['pdr'], 'delay': r['delay'], 'hops': r['hops'],
           'overhead': r['overhead'], 'throughput': r['throughput'], 'qos': r['qos'],
           'successes': r['successes'], 'delays': r['delays'],
           'train_returns': [float(x) for x in hist['rewards']],
           'eval_step_rewards': [float(x) for x in step_r],
           'eval_returns': [float(x) for x in ep_ret],
           'minutes': (time.time() - t0) / 60}
    print(f"  ✔ {prof:24s} seed={seed}  PDR={r['pdr']*100:5.1f}%  "
          f"Delay={r['delay']:.2f}ms  ({out['minutes']:.1f} min)", flush=True)
    return out


def random_policy_returns(n=400):
    """پاداش‌های گام/قسمت تحت سیاست تصادفی (پوشش بخش‌های بد فضای پاداش)."""
    from config import ABLATION_PROFILES
    from vanet_env import VANETEnvironment
    env = VANETEnvironment(NV, ABLATION_PROFILES['HEAD-RL'])
    np.random.seed(7)
    steps, rets = [], []
    for i in range(n):
        env.reset(seed=50_000 + i); done = False; G = 0.0
        while not done:
            a = np.random.randint(0, max(len(env.current_neighbors), 1))
            _, r, done, _ = env.step(a); steps.append(r); G += r
        rets.append(G)
    return steps, rets


def main():
    t0 = time.time()
    jobs = [(p, s) for s in SEEDS for p in PROFILES]
    print(f"Running {len(jobs)} jobs ({EP_ABL} episodes each) ...", flush=True)
    with Pool(processes=4) as pool:
        outs = pool.map(_run, jobs, chunksize=1)
    with open(os.path.join(RES, OUT_RAW), 'w') as f:
        json.dump(outs, f)
    print(f"done in {(time.time()-t0)/60:.1f} min")


if __name__ == '__main__':
    main()
