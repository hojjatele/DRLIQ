"""
plots.py — تولید نمودارهای حرفه‌ای و باکیفیتِ پایان‌نامه
=========================================================
همه‌ی نمودارها با سبک یکنواخت، DPI بالا و برچسب انگلیسی تولید می‌شوند و در
پوشه‌ی figures/ ذخیره می‌شوند. الگوریتم پیشنهادی (HEAD-RL) همواره با رنگ سبزِ
شاخص و خط ضخیم متمایز است.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager  # noqa
import matplotlib as mpl

mpl.rcParams.update({
    'figure.dpi':        120,
    'savefig.dpi':       180,
    'font.size':         11,
    'axes.titlesize':    12,
    'axes.titleweight':  'bold',
    'axes.labelsize':    11,
    'axes.grid':         True,
    'grid.alpha':        0.30,
    'grid.linestyle':    '--',
    'axes.axisbelow':    True,
    'legend.framealpha': 0.92,
    'figure.facecolor':  'white',
})

OUT = os.path.join(os.path.dirname(__file__), 'figures')
os.makedirs(OUT, exist_ok=True)

# پالت رنگ ثابت برای هر الگوریتم
COLORS = {
    'HEAD-RL':   '#27ae60',   # سبز شاخص (پیشنهادی)
    'DRLIQ':     '#2980b9',   # آبی
    'GPSR':      '#e67e22',   # نارنجی
    'AODV':      '#16a085',   # سبز-آبی
    'DSR':       '#d35400',   # نارنجی تیره
    'GreedyQoS': '#8e44ad',   # بنفش
    'Random':    '#95a5a6',   # خاکستری
}
MARKERS = {'HEAD-RL': 'o', 'DRLIQ': 's', 'GPSR': '^', 'AODV': 'v',
           'DSR': 'P', 'GreedyQoS': 'D', 'Random': 'x'}


def _c(name):  return COLORS.get(name, '#34495e')
def _m(name):  return MARKERS.get(name, 'o')
def _save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✔ {name}")
    return path


# ════════════════════════════════════════════════════════════════════
# ۱) منحنی‌های آموزش (همگرایی)
# ════════════════════════════════════════════════════════════════════
def plot_training_curves(hist, title='HEAD-RL Training Dynamics'):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9))
    fig.suptitle(title, fontsize=15, fontweight='bold')
    ep = np.arange(1, len(hist['rewards']) + 1)

    a = ax[0, 0]
    a.plot(ep, hist['rewards'], color='#bdc3c7', lw=0.6, alpha=0.7, label='Episode')
    a.plot(ep, hist['avg_rewards'], color=_c('HEAD-RL'), lw=2.2, label='Moving Avg (100)')
    a.set(xlabel='Episode', ylabel='Cumulative Reward', title='(a) Training Reward')
    a.legend(loc='lower right')

    ev = hist['eval_ep']
    a = ax[0, 1]
    a.plot(ev, np.array(hist['pdr']) * 100, color=_c('HEAD-RL'), lw=2.2, marker='o', ms=4)
    a.axhline(90, color='crimson', ls=':', lw=1.4, label='Target 90%')
    a.set(xlabel='Episode', ylabel='PDR (%)', title='(b) Packet Delivery Ratio')
    a.legend(loc='lower right')

    a = ax[0, 2]
    a.plot(ev, hist['delay'], color=_c('GPSR'), lw=2.2, marker='s', ms=4)
    a.set(xlabel='Episode', ylabel='Avg Delay (ms)', title='(c) End-to-End Delay')

    a = ax[1, 0]
    a.plot(ev, hist['hops'], color=_c('GreedyQoS'), lw=2.2, marker='D', ms=4)
    a.set(xlabel='Episode', ylabel='Avg Hop Count', title='(d) Path Length')

    a = ax[1, 1]
    a.plot(ev, hist['loss'], color='#c0392b', lw=1.8)
    a.set(xlabel='Episode', ylabel='TD Loss', title='(e) Q-Network Loss')
    a.set_yscale('log')

    a = ax[1, 2]
    a.plot(ev, hist['eps'], color='#16a085', lw=2.0, label='ε (exploration)')
    a.set(xlabel='Episode', ylabel='ε', title='(f) Exploration & Discount')
    a2 = a.twinx(); a2.plot(ev, hist['gamma'], color='#8e44ad', lw=2.0, ls='--', label='γ')
    a2.set_ylabel('γ (adaptive)'); a2.grid(False)
    l1, lb1 = a.get_legend_handles_labels(); l2, lb2 = a2.get_legend_handles_labels()
    a.legend(l1 + l2, lb1 + lb2, loc='center right')

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    return _save(fig, 'fig01_training_curves.png')


# ════════════════════════════════════════════════════════════════════
# ۲) مقایسه‌ی همگرایی HEAD-RL در برابر DRLIQ
# ════════════════════════════════════════════════════════════════════
def plot_convergence_compare(hist_h, hist_d):
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Convergence Comparison: HEAD-RL vs. DRLIQ', fontsize=14, fontweight='bold')

    ep_h = np.arange(1, len(hist_h['avg_rewards']) + 1)
    ep_d = np.arange(1, len(hist_d['avg_rewards']) + 1)
    ax[0].plot(ep_h, hist_h['avg_rewards'], color=_c('HEAD-RL'), lw=2.4, label='HEAD-RL')
    ax[0].plot(ep_d, hist_d['avg_rewards'], color=_c('DRLIQ'), lw=2.0, ls='--', label='DRLIQ')
    ax[0].set(xlabel='Episode', ylabel='Avg Reward (MA-100)', title='(a) Reward Convergence')
    ax[0].legend()

    ax[1].plot(hist_h['eval_ep'], np.array(hist_h['pdr']) * 100,
               color=_c('HEAD-RL'), lw=2.4, marker='o', ms=4, label='HEAD-RL')
    ax[1].plot(hist_d['eval_ep'], np.array(hist_d['pdr']) * 100,
               color=_c('DRLIQ'), lw=2.0, ls='--', marker='s', ms=4, label='DRLIQ')
    ax[1].set(xlabel='Episode', ylabel='PDR (%)', title='(b) PDR Convergence')
    ax[1].legend(loc='lower right')

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save(fig, 'fig02_convergence_compare.png')


# ════════════════════════════════════════════════════════════════════
# ۳) نمودار میله‌ای مقایسه‌ی الگوریتم‌ها (چند معیار)
# ════════════════════════════════════════════════════════════════════
def plot_metric_bars(results):
    algos = list(results.keys())
    panels = [
        ('pdr',        'Packet Delivery Ratio (%)', 100, '%.1f', True),
        ('delay',      'Avg End-to-End Delay (ms)',   1, '%.2f', False),
        ('overhead',   'Normalized Routing Load',     1, '%.2f', False),
        ('throughput', 'Avg Throughput (Mbps)',       1, '%.2f', True),
    ]
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Algorithm Performance Comparison', fontsize=15, fontweight='bold')
    for axi, (key, ylabel, scale, fmt, higher) in zip(ax.flat, panels):
        vals = [results[a][key] * scale for a in algos]
        cols = [_c(a) for a in algos]
        bars = axi.bar(algos, vals, color=cols, edgecolor='white', width=0.62)
        # برجسته‌سازی بهترین
        best = int(np.argmax(vals) if higher else np.argmin(vals))
        bars[best].set_edgecolor('black'); bars[best].set_linewidth(2.2)
        for b, v in zip(bars, vals):
            axi.text(b.get_x() + b.get_width() / 2, v, fmt % v,
                     ha='center', va='bottom', fontsize=10, fontweight='bold')
        axi.set_ylabel(ylabel); axi.set_title(ylabel)
        axi.margins(y=0.18)
        axi.tick_params(axis='x', labelrotation=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, 'fig03_metric_bars.png')


# ════════════════════════════════════════════════════════════════════
# ۴) تحلیل مقیاس‌پذیری
# ════════════════════════════════════════════════════════════════════
def plot_scalability(counts, sc, title='Scalability Analysis'):
    panels = [('pdr', 'PDR (%)', 100), ('delay', 'Avg Delay (ms)', 1),
              ('throughput', 'Throughput (Mbps)', 1), ('overhead', 'Routing Load', 1)]
    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=15, fontweight='bold')
    for axi, (key, ylabel, scale) in zip(ax.flat, panels):
        for algo in sc:
            vals = [sc[algo][n][key] * scale for n in counts]
            lw = 2.6 if algo == 'HEAD-RL' else 1.8
            axi.plot(counts, vals, marker=_m(algo), color=_c(algo),
                     lw=lw, ms=7, label=algo)
        axi.set(xlabel='Number of Vehicles', ylabel=ylabel, title=ylabel)
        axi.legend(fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return _save(fig, 'fig04_scalability.png')


# ════════════════════════════════════════════════════════════════════
# ۵) CDF تأخیر
# ════════════════════════════════════════════════════════════════════
def plot_delay_cdf(results):
    fig, axx = plt.subplots(figsize=(9, 6))
    for a in results:
        d = np.sort(results[a].get('delays', []))
        if len(d) == 0:
            continue
        y = np.arange(1, len(d) + 1) / len(d)
        lw = 2.6 if a == 'HEAD-RL' else 1.8
        axx.plot(d, y, color=_c(a), lw=lw, label=a)
    axx.set(xlabel='End-to-End Delay (ms)', ylabel='CDF',
            title='Cumulative Distribution of End-to-End Delay')
    axx.legend()
    fig.tight_layout()
    return _save(fig, 'fig05_delay_cdf.png')


# ════════════════════════════════════════════════════════════════════
# ۶) جعبه‌ای (Box plot) تأخیر و هاپ
# ════════════════════════════════════════════════════════════════════
def plot_boxplots(results):
    algos = list(results.keys())
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle('Performance Distribution (Box Plots)', fontsize=14, fontweight='bold')
    for axi, (key, ylabel, title) in zip(
            ax, [('delays', 'Delay (ms)', '(a) Delay Distribution'),
                 ('hop_list', 'Hop Count', '(b) Hop-Count Distribution')]):
        data = [results[a].get(key, []) for a in algos]
        bp = axi.boxplot(data, labels=algos, patch_artist=True, showfliers=False,
                         medianprops=dict(color='black', lw=1.6))
        for patch, a in zip(bp['boxes'], algos):
            patch.set_facecolor(_c(a)); patch.set_alpha(0.75)
        axi.set_ylabel(ylabel); axi.set_title(title)
        axi.tick_params(axis='x', labelrotation=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save(fig, 'fig06_boxplots.png')


# ════════════════════════════════════════════════════════════════════
# ۷) نمودار راداری (Spider) معیارهای نرمال‌شده
# ════════════════════════════════════════════════════════════════════
def plot_radar(results):
    labels = ['PDR', 'Low Delay', 'Throughput', 'Low Load', 'QoS']
    keys   = ['pdr', 'delay', 'throughput', 'overhead', 'qos']
    invert = [False, True, False, True, False]
    algos = list(results.keys())

    norm = {}
    for k, inv in zip(keys, invert):
        vals = np.array([results[a][k] for a in algos], dtype=float)
        lo, hi = vals.min(), vals.max()
        rng = (hi - lo) or 1.0
        n = (vals - lo) / rng
        norm[k] = (1 - n) if inv else n

    ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    ang += ang[:1]
    fig, axx = plt.subplots(figsize=(8.5, 8.5), subplot_kw=dict(polar=True))
    for i, a in enumerate(algos):
        vv = [norm[k][i] for k in keys]; vv += vv[:1]
        lw = 2.8 if a == 'HEAD-RL' else 1.8
        axx.plot(ang, vv, color=_c(a), lw=lw, label=a, marker=_m(a), ms=5)
        if a == 'HEAD-RL':
            axx.fill(ang, vv, color=_c(a), alpha=0.18)
    axx.set_xticks(ang[:-1]); axx.set_xticklabels(labels, fontsize=11)
    axx.set_ylim(0, 1.05); axx.set_title('Normalized Multi-Metric Profile',
                                         fontsize=14, fontweight='bold', pad=20)
    axx.legend(loc='upper right', bbox_to_anchor=(1.25, 1.10))
    fig.tight_layout()
    return _save(fig, 'fig07_radar.png')


# ════════════════════════════════════════════════════════════════════
# ۸) مطالعه‌ی Ablation (سهم هر مؤلفه)
# ════════════════════════════════════════════════════════════════════
def plot_ablation(ab):
    names = list(ab.keys())
    pdr = [ab[n]['pdr'] * 100 for n in names]
    dly = [ab[n]['delay'] for n in names]
    x = np.arange(len(names))
    fig, ax1 = plt.subplots(figsize=(11, 6))
    fig.suptitle('Ablation Study — Contribution of Each Component',
                 fontsize=14, fontweight='bold')
    cols = [_c('HEAD-RL') if n == 'HEAD-RL' else '#7f8c8d' for n in names]
    bars = ax1.bar(x - 0.2, pdr, width=0.4, color=cols, label='PDR (%)', edgecolor='white')
    for b, v in zip(bars, pdr):
        ax1.text(b.get_x() + b.get_width() / 2, v, f'{v:.1f}', ha='center',
                 va='bottom', fontsize=9, fontweight='bold')
    ax1.set_ylabel('PDR (%)'); ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=12)
    ax1.set_ylim(0, max(pdr) * 1.2)
    ax2 = ax1.twinx()
    ax2.plot(x, dly, color='#c0392b', marker='o', lw=2.2, label='Delay (ms)')
    ax2.set_ylabel('Avg Delay (ms)'); ax2.grid(False)
    l1, lb1 = ax1.get_legend_handles_labels(); l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc='upper left')
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save(fig, 'fig08_ablation.png')


# ════════════════════════════════════════════════════════════════════
# ۹) Heatmap نرخ تحویل (الگوریتم × تعداد خودرو)
# ════════════════════════════════════════════════════════════════════
def plot_heatmap(counts, sc, key='pdr', title='PDR Heatmap (%)'):
    algos = list(sc.keys())
    M = np.array([[sc[a][n][key] * (100 if key == 'pdr' else 1) for n in counts]
                  for a in algos])
    fig, axx = plt.subplots(figsize=(1.4 * len(counts) + 2, 0.9 * len(algos) + 2))
    im = axx.imshow(M, cmap='YlGn', aspect='auto')
    axx.set_xticks(range(len(counts))); axx.set_xticklabels(counts)
    axx.set_yticks(range(len(algos))); axx.set_yticklabels(algos)
    axx.set_xlabel('Number of Vehicles'); axx.set_title(title)
    for i in range(len(algos)):
        for j in range(len(counts)):
            axx.text(j, i, f'{M[i, j]:.1f}', ha='center', va='center',
                     color='black', fontsize=10, fontweight='bold')
    fig.colorbar(im, ax=axx, shrink=0.85)
    fig.tight_layout()
    return _save(fig, 'fig09_heatmap_pdr.png')


# ════════════════════════════════════════════════════════════════════
# ۱۱) تصویرسازیِ توپولوژی شبکه و مسیرِ انتخابی
# ════════════════════════════════════════════════════════════════════
def plot_topology(positions, edges, src, dst, route_h=None, route_g=None,
                  title='Network Topology & Selected Route'):
    fig, axx = plt.subplots(figsize=(9, 9))
    # یال‌های همسایگی
    for (x1, y1), (x2, y2) in edges:
        axx.plot([x1, x2], [y1, y2], color='#dfe6e9', lw=0.5, zorder=1)
    px = [p[0] for p in positions]; py = [p[1] for p in positions]
    axx.scatter(px, py, s=28, color='#74b9ff', edgecolor='white', zorder=2, label='Vehicles')
    if route_g:
        gx = [p[0] for p in route_g]; gy = [p[1] for p in route_g]
        axx.plot(gx, gy, color=_c('GPSR'), lw=2.4, ls='--', marker='s', ms=6,
                 zorder=3, label='GPSR route')
    if route_h:
        hx = [p[0] for p in route_h]; hy = [p[1] for p in route_h]
        axx.plot(hx, hy, color=_c('HEAD-RL'), lw=3.0, marker='o', ms=7,
                 zorder=4, label='HEAD-RL route')
    axx.scatter([src[0]], [src[1]], s=240, marker='*', color='#00b894',
                edgecolor='black', zorder=5, label='Source')
    axx.scatter([dst[0]], [dst[1]], s=240, marker='X', color='#d63031',
                edgecolor='black', zorder=5, label='Destination')
    axx.set(xlabel='X (m)', ylabel='Y (m)', title=title)
    axx.legend(loc='upper right', fontsize=9)
    axx.set_aspect('equal', adjustable='box')
    fig.tight_layout()
    return _save(fig, 'fig11_topology_route.png')


# ════════════════════════════════════════════════════════════════════
# ۱۰) درصد بهبود HEAD-RL نسبت به رقبا
# ════════════════════════════════════════════════════════════════════
def plot_improvement(results, base='HEAD-RL'):
    others = [a for a in results if a != base]
    metrics = [('pdr', 'PDR', True), ('delay', 'Delay', False),
               ('overhead', 'Routing Load', False), ('throughput', 'Throughput', True)]
    x = np.arange(len(others)); w = 0.2
    fig, axx = plt.subplots(figsize=(11, 6))
    fig.suptitle(f'Relative Improvement of {base} over Baselines (%)',
                 fontsize=14, fontweight='bold')
    palette = ['#27ae60', '#2980b9', '#e67e22', '#8e44ad']
    for i, (k, lbl, higher) in enumerate(metrics):
        imp = []
        for o in others:
            b, ov = results[base][k], results[o][k]
            if ov == 0:
                imp.append(0); continue
            imp.append((b - ov) / abs(ov) * 100 if higher else (ov - b) / abs(ov) * 100)
        axx.bar(x + (i - 1.5) * w, imp, width=w, label=lbl, color=palette[i], edgecolor='white')
    axx.axhline(0, color='black', lw=1)
    axx.set_xticks(x); axx.set_xticklabels(others)
    axx.set_ylabel('Improvement (%)'); axx.legend()
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save(fig, 'fig10_improvement.png')
