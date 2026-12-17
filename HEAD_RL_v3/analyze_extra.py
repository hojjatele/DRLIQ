"""
analyze_extra.py — تحلیل خروجی extra_experiments.py و تولید نمودارها/جداول
==========================================================================
  • جدول فروکاستِ گسترده: میانگین ± انحراف معیار روی بذرهای آموزشی، و
    اختلاف جفتیِ PDR با HEAD-RL کامل به همراه بازه‌ی اطمینان ۹۵٪ (bootstrap
    روی سناریوها و بذرها)
  • کران‌های تحلیلی پاداش و مقایسه با بیشینه/کمینه‌ی مشاهده‌شده
  • fig08_ablation.png (بازتولید) و fig12_reward_bounds.png (جدید)
"""
import os, json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from config import REWARD_CONFIG as RC, CLUSTER_CONFIG, LINK_CONFIG, \
    TRAINING_CONFIG, VEHICLE_CONFIG, SIMULATION_AREA

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results'); FIG = os.path.join(HERE, 'figures')
mpl.rcParams.update({'savefig.dpi': 180, 'font.size': 11, 'axes.grid': True,
                     'grid.alpha': 0.3, 'grid.linestyle': '--'})

# ─────────────────────────── کران‌های تحلیلی پاداش ───────────────────────────
def reward_bounds():
    sF, gP = RC['shaping_scale'], 0.99
    T = TRAINING_CONFIG['max_steps_per_episode']
    dmax = float(np.hypot(SIMULATION_AREA['width'], SIMULATION_AREA['height']))
    # |ΔΦ| حداکثر در یک گام: شعاع ارتباطی + جابه‌جاییِ مبدأ/مقصد در یک گام (2·v_max·dt)
    hop = (VEHICLE_CONFIG['communication_radius'] + 2 * VEHICLE_CONFIG['max_speed'] * 0.05) / dmax
    pmax = LINK_CONFIG['drop_clip']
    c, cd, bl = RC['step_cost'], RC['drop_penalty'], RC['lqs_bonus']
    # پاداش یک گام میانی
    F_hi, F_lo = sF * (hop + (1 - gP)), -sF * hop
    step_hi = F_hi - c + bl                    # LQS = 1 , p_drop = 0
    step_lo = F_lo - c - cd * pmax - bl        # LQS = 0 , p_drop = سقف
    deliv_hi = RC['goal_reward'] + RC['hop_efficiency'] * (T - 1) + RC['qos_delivery'] \
        + CLUSTER_CONFIG['delivery_ch_bonus']
    deliv_lo = RC['goal_reward']
    r_hi, r_lo = step_hi + deliv_hi, step_lo + RC['fail_penalty']
    # مجموع پاداش یک قسمت (تلسکوپی)
    def G_up(t):   # t = تعداد گام‌ها تا تحویل
        return sF * (1 + (1 - gP) * (t - 1)) + t * (bl - c) \
            + RC['goal_reward'] + RC['hop_efficiency'] * (T - t) + RC['qos_delivery'] \
            + CLUSTER_CONFIG['delivery_ch_bonus']
    G_hi = max(G_up(t) for t in range(1, T + 1))
    G_lo = -sF * gP + T * (-c - cd * pmax - bl) + RC['fail_penalty']
    # کران عملی: فاصله‌ی اولیه‌ی مبدأ-مقصد ≤ 0.7W
    d0 = 0.7 * SIMULATION_AREA['width'] / dmax
    G_hi_prac = max(G_up(t) - sF * (1 - d0) for t in range(1, T + 1))
    return dict(step_hi=step_hi, step_lo=step_lo, r_hi=r_hi, r_lo=r_lo,
                deliv_hi=deliv_hi, deliv_lo=deliv_lo, G_hi=G_hi, G_lo=G_lo,
                G_hi_practical=G_hi_prac, F_hi=F_hi, F_lo=F_lo, T=T)


def boot_ci(diff_mat, n=4000, rng=np.random.default_rng(0)):
    """diff_mat: (seeds, scenarios) اختلاف جفتی → بازه‌ی ۹۵٪ با bootstrap دو-سطحی."""
    S, N = diff_mat.shape
    m = []
    for _ in range(n):
        si = rng.integers(0, S, S); ni = rng.integers(0, N, N)
        m.append(diff_mat[si][:, ni].mean())
    return np.percentile(m, [2.5, 97.5])


def summarize(raw):
    """جدول خلاصه‌ی هر پیکربندی + اختلاف جفتیِ PDR با HEAD-RL و بازه‌ی اطمینان ۹۵٪."""
    profiles = []
    for r in raw:
        if r['profile'] not in profiles: profiles.append(r['profile'])
    by = {p: [r for r in raw if r['profile'] == p] for p in profiles}
    full = {r['seed']: np.array(r['successes'], float) for r in by['HEAD-RL']}
    fulld = {r['seed']: r['delay'] for r in by['HEAD-RL']}
    table = {}
    for p in profiles:
        rs = sorted(by[p], key=lambda r: r['seed'])
        pdr = np.array([r['pdr'] for r in rs]) * 100
        dly = np.array([r['delay'] for r in rs])
        hops = np.array([r['hops'] for r in rs])
        nrl = np.array([r['overhead'] for r in rs])
        diff = np.array([np.array(r['successes'], float) - full[r['seed']] for r in rs]) * 100
        lo, hi = boot_ci(diff) if p != 'HEAD-RL' else (0.0, 0.0)
        table[p] = dict(pdr_mean=pdr.mean(), pdr_std=pdr.std(ddof=1) if len(pdr) > 1 else 0,
                        pdr_seeds=pdr.tolist(), delay_seeds=dly.tolist(),
                        delay_mean=dly.mean(), delay_std=dly.std(ddof=1) if len(dly) > 1 else 0,
                        ddelay=float(np.mean([r['delay'] - fulld[r['seed']] for r in rs])),
                        hops_mean=hops.mean(), nrl_mean=nrl.mean(),
                        dpdr=diff.mean(), ci_lo=float(lo), ci_hi=float(hi), n_seeds=len(rs))
    return profiles, table


def print_table(profiles, table):
    print(f"{'profile':26s} {'PDR%':>12s} {'Delay ms':>12s} {'Hops':>5s} {'NRL':>6s} {'ΔPDR [95%CI]':>22s}")
    for p in profiles:
        t = table[p]
        print(f"{p:26s} {t['pdr_mean']:6.1f}±{t['pdr_std']:4.1f} {t['delay_mean']:6.2f}±{t['delay_std']:4.2f} "
              f"{t['hops_mean']:5.2f} {t['nrl_mean']:6.2f} {t['dpdr']:+6.1f} [{t['ci_lo']:+5.1f},{t['ci_hi']:+5.1f}]")


def main():
    raw = json.load(open(os.path.join(RES, 'ablation_ext_raw.json')))
    seeds = sorted({r['seed'] for r in raw})
    profiles, table = summarize(raw)
    long_path = os.path.join(RES, 'ablation_long_raw.json')
    long = None
    if os.path.exists(long_path):
        raw_long = json.load(open(long_path))
        lp, lt = summarize(raw_long)
        long = dict(profiles=lp, table=lt, seeds=sorted({r['seed'] for r in raw_long}),
                    episodes=5000)
        raw = raw + raw_long          # برای کران‌های مشاهده‌شده

    b = reward_bounds()
    tr = np.concatenate([np.array(r['train_returns']) for r in raw
                         if r['profile'] != 'DRLIQ' and r['profile'] != '-Shaping'])
    st = np.concatenate([np.array(r['eval_step_rewards']) for r in raw
                         if r['profile'] != 'DRLIQ' and r['profile'] != '-Shaping'])
    ev = np.concatenate([np.array(r['eval_returns']) for r in raw
                         if r['profile'] != 'DRLIQ' and r['profile'] != '-Shaping'])
    b.update(obs_G_max=float(tr.max()), obs_G_min=float(tr.min()),
             obs_r_max=float(st.max()), obs_r_min=float(st.min()),
             obs_evalG_max=float(ev.max()), obs_evalG_min=float(ev.min()),
             n_train_episodes=int(tr.size))
    json.dump({'table': table, 'bounds': b, 'seeds': seeds, 'profiles': profiles, 'long': long},
              open(os.path.join(RES, 'ablation_ext.json'), 'w'), indent=2)

    # ── چاپ جدول ──
    print(f"seeds={seeds}  (1800 episodes)")
    print_table(profiles, table)
    if long:
        print(f"\nseeds={long['seeds']}  (5000 episodes)")
        print_table(long['profiles'], long['table'])
    print(json.dumps(b, indent=1))

    # ── fig08: Ablation — اختلاف جفتی با بازه‌ی اطمینان ۹۵٪ ──
    order = profiles
    labels = {'HEAD-RL': 'HEAD-RL (full)', 'DRLIQ': 'DRLIQ (all off)'}
    y = np.arange(len(order))[::-1].astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(14, 7.2), sharey=True,
                           gridspec_kw=dict(width_ratios=[1.25, 1]))
    ttl = (f'Extended Ablation Study — {len(order)} configurations × {len(seeds)} seeds, '
           f'350 identical test scenarios')
    if long:
        ttl = (f'Extended Ablation Study — {len(order)} configs × {len(seeds)} seeds (1800 ep.) + '
               f'{len(long["profiles"])} configs × {len(long["seeds"])} seeds (5000 ep.), 350 identical test scenarios')
    fig.suptitle(ttl, fontsize=13, fontweight='bold')
    XL, XH = -9.5, 8.0
    a0 = ax[0]
    a0.axvline(0, color='#27ae60', lw=1.4)
    a0.text(-0.3, y.max() + 0.75, '← removal lowers PDR\n    (component helps)', ha='right', va='bottom', fontsize=8.5, color='#7b241c')
    a0.text(0.3, y.max() + 0.75, 'removal raises PDR →', ha='left', va='bottom', fontsize=8.5, color='#1e8449')
    a0.set_ylim(-0.8, y.max() + 1.7)
    for yi, p in zip(y, order):
        t = table[p]
        if p == 'HEAD-RL':
            a0.plot(0, yi, 'o', color='#27ae60', ms=9); continue
        c = '#2980b9' if p == 'DRLIQ' else ('#c0392b' if t['ci_hi'] < 0 else
                                            ('#1e8449' if t['ci_lo'] > 0 else '#555555'))
        # رنگ: قرمز = حذف به‌طور معنادار PDR را کاهش داده؛ سبز = به‌طور معنادار افزایش داده؛ خاکستری = غیرمعنادار
        m_, lo_, hi_ = t['dpdr'], t['ci_lo'], t['ci_hi']
        if m_ < XL:
            a0.annotate(f'{m_:+.1f} [{lo_:+.1f}, {hi_:+.1f}]  ◄ off-scale', xy=(XL, yi), xytext=(XL + 0.3, yi),
                        va='center', fontsize=9, color=c, fontweight='bold')
            continue
        a0.errorbar(m_, yi, xerr=[[m_ - lo_], [hi_ - m_]], fmt='o', color=c, ms=7, capsize=4, lw=1.6,
                    label='1800 episodes' if p == '-Fuzzy' else None)
        a0.text(hi_ + 0.25, yi + 0.12, f'{m_:+.1f}', fontsize=9, color=c, fontweight='bold')
    if long:
        lt = long['table']
        for yi, p in zip(y, order):
            if p in lt and p != 'HEAD-RL':
                t = lt[p]
                a0.errorbar(t['dpdr'], yi - 0.32, xerr=[[t['dpdr'] - t['ci_lo']], [t['ci_hi'] - t['dpdr']]],
                            fmt='D', color='#8e44ad', ms=6, capsize=3, lw=1.3,
                            label='5000 episodes' if p == '-Fuzzy' else None)
        a0.legend(loc='lower right', fontsize=9)
    a0.set_xlim(XL, XH)
    a0.set_yticks(y); a0.set_yticklabels([labels.get(p, p) for p in order])
    a0.set_xlabel('ΔPDR vs. full HEAD-RL (percentage points), paired, 95% bootstrap CI')
    a0.set_title('(a) Change in PDR when a component is removed')
    a1 = ax[1]
    cols = ['#27ae60' if p == 'HEAD-RL' else ('#2980b9' if p == 'DRLIQ' else '#95a5a6') for p in order]
    DH = 8.5
    dm = [table[p]['delay_mean'] for p in order]; ds = [table[p]['delay_std'] for p in order]
    a1.barh(y, [min(v, DH) for v in dm], xerr=[s_ if v < DH else 0 for v, s_ in zip(dm, ds)],
            color=cols, capsize=3, edgecolor='white')
    for yi, v, s_ in zip(y, dm, ds):
        a1.text(min(v, DH) - (1.6 if v >= DH else -0.08 - s_), yi + 0.15,
                f'{v:.2f}' + (' ►' if v >= DH else ''), fontsize=9, fontweight='bold',
                color='white' if v >= DH else 'black')
    a1.axvline(table['HEAD-RL']['delay_mean'], color='#27ae60', ls='--', lw=1.2)
    a1.set_xlim(4.5, DH); a1.set_xlabel('Avg end-to-end delay (ms), mean ± std over seeds')
    a1.set_title('(b) End-to-end delay (1800 episodes)')
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(FIG, 'fig08_ablation.png'), bbox_inches='tight'); plt.close(fig)

    # ── fig12: کران‌های پاداش + ساختار محدب/خطی-تکه‌ای پاداش گام ──
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.0))
    fig.suptitle('Boundedness and Structure of the HEAD-RL Reward', fontsize=13, fontweight='bold')
    a = ax[0]
    a.hist(tr, bins=80, color='#95a5a6', alpha=0.85, label=f'Observed episode returns (n={tr.size:,})')
    a.axvline(b['G_hi'], color='crimson', lw=2, label=f'Analytic upper bound $G_{{max}}$={b["G_hi"]:.1f}')
    a.axvline(b['G_hi_practical'], color='crimson', lw=1.5, ls='--',
              label=f'Practical bound (d0≤0.7W)={b["G_hi_practical"]:.1f}')
    a.axvline(b['G_lo'], color='#2c3e50', lw=2, label=f'Analytic lower bound $G_{{min}}$={b["G_lo"]:.1f}')
    a.axvline(tr.max(), color='#27ae60', lw=1.5, ls=':', label=f'Observed max={tr.max():.1f}')
    a.set(xlabel='Episode return G', ylabel='Count', title='(a) Episode return vs analytic bounds')
    a.set_yscale('log'); a.legend(fontsize=8.5, loc='upper left')
    a = ax[1]
    pe = np.linspace(0, 0.6, 200); dphi = np.linspace(-0.1424, 0.1424, 200)
    PE, DP = np.meshgrid(pe, dphi)
    P_int = 0.4
    pdrop = np.minimum(LINK_CONFIG['drop_from_pe'] * PE + LINK_CONFIG['drop_from_intr'] * P_int,
                       LINK_CONFIG['drop_clip'])
    R = RC['shaping_scale'] * DP - RC['step_cost'] - RC['drop_penalty'] * pdrop
    cs = a.contourf(PE, DP, R, levels=20, cmap='RdYlGn')
    a.contour(PE, DP, R, levels=10, colors='k', linewidths=0.4)
    knee = (LINK_CONFIG['drop_clip'] - LINK_CONFIG['drop_from_intr'] * P_int) / LINK_CONFIG['drop_from_pe']
    a.axvline(knee, color='k', ls='--', lw=1.2)
    a.text(knee - 0.01, -0.125, 'p_drop saturates →\n(piecewise-linear kink)', fontsize=8.5, ha='right',
           bbox=dict(fc='white', ec='none', alpha=0.7))
    fig.colorbar(cs, ax=a, label='step reward (LQS term = 0)')
    a.set(xlabel='Bit error rate  Pe', ylabel='Potential progress  ΔΦ = Φ(s\') − Φ(s)',
          title='(b) Step reward surface: convex, piecewise-linear')
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(os.path.join(FIG, 'fig12_reward_bounds.png'), bbox_inches='tight'); plt.close(fig)
    print('figures saved')


if __name__ == '__main__':
    main()
