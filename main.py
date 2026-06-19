"""神经风格迁移 —— 实验主程序。

依次完成:
  实验1 主结果: 一张内容图 x 三种名画风格;
  实验2 风格/内容权重比 对风格化强度的影响;
  实验3 不同 VGG 层 对迁移效果的影响(浅层纹理 vs 深层结构);
  实验4 初始化方式(内容图 vs 随机噪声)的影响;
  实验5 损失收敛曲线;
  实验6 平均池化 vs 最大池化。
所有结果图保存到 results/。

运行: python main.py
"""
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS"]
plt.rcParams["axes.unicode_minus"] = False

import nst

OUT = "results"
CONTENT = "images/content_tubingen.jpg"
STYLES = {
    "Starry Night (Van Gogh)": "images/style_starry.jpg",
    "Great Wave (Hokusai)": "images/style_wave.jpg",
    "Composition (Kandinsky)": "images/style_kandinsky.jpg",
}


def img_np(tensor):
    return np.array(nst.to_pil(tensor))


def run(content_path, style_path, size, **kw):
    c = nst.load_image(content_path, size=size)
    s = nst.load_image(style_path, size=size)
    t0 = time.time()
    out, hist = nst.run_style_transfer(c, s, **kw)
    print(f"    ({time.time()-t0:.1f}s)")
    return c, s, out, hist


def exp_main():
    """实验1: 内容图 x 三种风格的主结果。"""
    print("[1] main results ...")
    rows = []
    for name, path in STYLES.items():
        print(f"  -> {name}")
        c, s, out, hist = run(CONTENT, path, size=384,
                              num_steps=300, style_weight=1e6)
        rows.append((name, img_np(c), img_np(s), img_np(out)))
        nst.to_pil(out).save(os.path.join(OUT, f"out_{name.split()[0].lower()}.png"))
        if "Starry" in name:
            _plot_loss(hist)

    fig, ax = plt.subplots(len(rows), 3, figsize=(13, 4.2 * len(rows)))
    col_titles = ["Content", "Style", "Stylized result"]
    for r, (name, ci, si, oi) in enumerate(rows):
        for cidx, im in enumerate([ci, si, oi]):
            ax[r, cidx].imshow(im)
            ax[r, cidx].axis("off")
            if r == 0:
                ax[r, cidx].set_title(col_titles[cidx], fontsize=13)
        ax[r, 1].set_title(f"{col_titles[1]}: {name}", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_main.png"), dpi=140)
    plt.close()


def _plot_loss(hist):
    import matplotlib.ticker as mticker
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(hist["total"], label="total")
    ax.plot(hist["content"], label="content")
    ax.plot(hist["style"], label="style")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("iteration")
    ax.set_ylabel("loss (log scale)")
    ax.set_title("Loss convergence (Starry Night, L-BFGS)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_loss.png"), dpi=140)
    plt.close()
    print("[5] loss curve saved")


def exp_weight():
    """实验2: 风格/内容权重比的影响。"""
    print("[2] style weight ratio ...")
    weights = [1e4, 1e5, 1e6, 1e7]
    outs = []
    for w in weights:
        print(f"  -> style_weight={w:.0e}")
        _, _, out, _ = run(CONTENT, STYLES["Starry Night (Van Gogh)"],
                           size=256, num_steps=200, style_weight=w)
        outs.append((w, img_np(out)))

    fig, ax = plt.subplots(1, len(weights), figsize=(4 * len(weights), 4.2))
    for k, (w, im) in enumerate(outs):
        ax[k].imshow(im)
        ax[k].set_title(f"style/content = {w:.0e}")
        ax[k].axis("off")
    fig.suptitle("Effect of style-to-content weight ratio", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_weight.png"), dpi=140)
    plt.close()


def exp_layers():
    """实验3: 不同 VGG 风格层的影响。"""
    print("[3] style layers ...")
    configs = [
        ("Shallow (conv1_1,conv2_1)", [0, 5]),
        ("Deep (conv4_1,conv5_1)", [19, 28]),
        ("All (conv1_1~conv5_1)", [0, 5, 10, 19, 28]),
    ]
    outs = []
    for title, layers in configs:
        print(f"  -> {title}")
        _, _, out, _ = run(CONTENT, STYLES["Starry Night (Van Gogh)"],
                           size=256, num_steps=200, style_weight=1e6,
                           style_layers=layers)
        outs.append((title, img_np(out)))

    fig, ax = plt.subplots(1, len(configs), figsize=(4.3 * len(configs), 4.4))
    for k, (title, im) in enumerate(outs):
        ax[k].imshow(im)
        ax[k].set_title(title, fontsize=11)
        ax[k].axis("off")
    fig.suptitle("Effect of which VGG layers are used for style", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_layers.png"), dpi=140)
    plt.close()


def exp_init():
    """实验4: 初始化方式(内容图 vs 噪声)。"""
    print("[4] initialization ...")
    outs = []
    for init in ["content", "noise"]:
        print(f"  -> init={init}")
        _, _, out, _ = run(CONTENT, STYLES["Starry Night (Van Gogh)"],
                           size=256, num_steps=300, style_weight=1e6, init=init)
        outs.append((init, img_np(out)))

    fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    for k, (init, im) in enumerate(outs):
        ax[k].imshow(im)
        ax[k].set_title(f"init = {init}")
        ax[k].axis("off")
    fig.suptitle("Effect of initialization", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_init.png"), dpi=140)
    plt.close()


def exp_pool():
    """实验6: 平均池化 vs 最大池化。"""
    print("[6] avg-pool vs max-pool ...")
    outs = []
    for ap, name in [(True, "Average pooling"), (False, "Max pooling")]:
        print(f"  -> {name}")
        _, _, out, _ = run(CONTENT, STYLES["Starry Night (Van Gogh)"],
                           size=256, num_steps=200, style_weight=1e6,
                           use_avgpool=ap)
        outs.append((name, img_np(out)))

    fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    for k, (name, im) in enumerate(outs):
        ax[k].imshow(im)
        ax[k].set_title(name)
        ax[k].axis("off")
    fig.suptitle("Average pooling vs Max pooling", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_pool.png"), dpi=140)
    plt.close()


def exp_multi_content():
    """实验7: 同一风格迁移到多张不同内容图(验证泛化性)。"""
    print("[7] multiple content images ...")
    contents = [
        ("Tübingen", "images/content_tubingen.jpg"),
        ("Golden Gate", "images/content_bridge.jpg"),
        ("Waterfall", "images/content_falls.jpg"),
        ("Cat", "images/content_cat.jpg"),
    ]
    style_path = STYLES["Starry Night (Van Gogh)"]
    pairs = []
    for name, path in contents:
        print(f"  -> {name}")
        c, s, out, _ = run(path, style_path, size=320,
                          num_steps=250, style_weight=1e6)
        pairs.append((name, img_np(c), img_np(out)))

    n = len(pairs)
    fig, ax = plt.subplots(2, n, figsize=(3.6 * n, 7.4))
    for k, (name, ci, oi) in enumerate(pairs):
        ax[0, k].imshow(ci)
        ax[0, k].set_title(name)
        ax[0, k].axis("off")
        ax[1, k].imshow(oi)
        ax[1, k].axis("off")
    ax[0, 0].set_ylabel("content")
    fig.suptitle("Same style (Starry Night) transferred to different contents",
                 fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_multi_content.png"), dpi=140)
    plt.close()


def exp_style_interp():
    """实验8: 两种风格之间的插值过渡。"""
    print("[8] style interpolation ...")
    content = nst.load_image(CONTENT, size=320)
    style_a = nst.load_image(STYLES["Starry Night (Van Gogh)"], size=320)
    style_b = nst.load_image(STYLES["Great Wave (Hokusai)"], size=320)

    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    outs = []
    for a in alphas:
        print(f"  -> alpha={a}")
        t0 = time.time()
        out = nst.run_style_interpolation(content, style_a, style_b, alpha=a,
                                          num_steps=250, style_weight=1e6)
        print(f"    ({time.time()-t0:.1f}s)")
        outs.append((a, img_np(out)))

    fig, ax = plt.subplots(1, len(alphas), figsize=(3.6 * len(alphas), 4.0))
    for k, (a, im) in enumerate(outs):
        ax[k].imshow(im)
        ax[k].set_title(f"alpha = {a}\n({1-a:.2f}·Starry + {a:.2f}·Wave)", fontsize=10)
        ax[k].axis("off")
    fig.suptitle("Style interpolation: Starry Night  <->  Great Wave", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_style_interp.png"), dpi=140)
    plt.close()


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(OUT, exist_ok=True)

    t0 = time.time()
    exp_main()
    exp_weight()
    exp_layers()
    exp_init()
    exp_pool()
    exp_multi_content()
    exp_style_interp()
    print(f"All experiments done in {time.time()-t0:.1f}s. See {OUT}/.")
