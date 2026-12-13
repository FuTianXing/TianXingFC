"""B12/B13 外部数据结构对表计算（2026-12-13）。

只做解析反解与带内读数，不引入新判据：
- B12 闭式：eps(w)=1+beta^2/(wr^2-w^2)，wr=w_TO，beta^2=w_LO^2-w_TO^2，
  w0^2=wr^2+beta^2/3；禁带 (wr, sqrt(wr^2+beta^2))，带内 mu=2 asinh(sqrt(-w^2 eps)/2)。
- B13 软模比：外部软模频率平方比，仅作结构对表，不作体系判据量。
"""
import json
import math


def band(t_to, t_lo):
    b2 = t_lo ** 2 - t_to ** 2
    w0 = math.sqrt(t_to ** 2 + b2 / 3.0)
    mid = 0.5 * (t_to + t_lo)
    eps_mid = 1.0 + b2 / (t_to ** 2 - mid ** 2)
    mu_mid = 2.0 * math.asinh(math.sqrt(-mid ** 2 * eps_mid) / 2.0)
    return {
        "to": t_to,
        "lo": t_lo,
        "beta2": b2,
        "beta": math.sqrt(b2),
        "omega0": w0,
        "band": [t_to, t_lo],
        "eps_mid": eps_mid,
        "mu_mid": mu_mid,
    }


lif = band(312.0, 660.0)
nacl = band(164.0, 264.0)

lif_ratio = 660.0 / 312.0
lif_eps = math.sqrt(9.0 / 1.9)
nacl_ratio = 264.0 / 164.0
nacl_eps = math.sqrt(5.9 / 2.25)

sto_rt = 2.70
sto_low = 0.24

out = {
    "lif": lif,
    "nacl": nacl,
    "lst": {
        "lif_ratio": lif_ratio,
        "lif_eps_ratio": lif_eps,
        "lif_dev": lif_ratio / lif_eps - 1.0,
        "nacl_ratio": nacl_ratio,
        "nacl_eps_ratio": nacl_eps,
        "nacl_dev": nacl_ratio / nacl_eps - 1.0,
    },
    "b13": {
        "sto_rt_thz": sto_rt,
        "sto_low_thz": sto_low,
        "sto_soft_ratio": (sto_low / sto_rt) ** 2,
    },
}
print(json.dumps(out, ensure_ascii=False, indent=1))
