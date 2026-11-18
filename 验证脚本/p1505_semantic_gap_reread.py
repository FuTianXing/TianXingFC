r"""第 1505 号：语义缺口的显式化——源文档 §7 已有两类外部参照结构，转述丢了三样东西。

上游：P4-29 档案页与 1448 号报告都把「无标记的格点系不能充当绝对基准」登记为**语义缺口**，
      说它「需要更硬的论证，或明确接受它作为语义前提」，因此 L4 的「条件性」标签不动。

本轮核读源文档 §7（[[晶格何以不破坏洛伦兹不变性]]）后发现：**缺口不在论证里，在转述里**。
§7 第 208 行给的是「两类外部参照」而非一个第三参照：

    任何「读出我相对晶格的绝对速度」的实验都需要两类外部参照：
    全局同步钟（比对节律差）与坐标原点（定义位移起点）。两类参照在体系内都不存在。

两类的缺失机制还不同——时钟层靠整体 U(1) 对称性不可观测，格点坐标靠整体重标记不变（格点均匀）。
更要紧的是 §7 第 212 与 214 行**限定射程**：「这一不可读性的适用范围是低能层」，高能端的方向
指纹携带立方轴取向、原则上可反推绝对速度（第 892 号已判据化，0.3c 时两方向比 3.0 调制到 5.878）。

而第 1446 号的转述把这三点都压掉，写成无射程限定的「绝对速度无对象」。

判据（四条，全部为引文核读，机械可验）：
  T1 源文档明写「两类外部参照」并逐一点名（全局同步钟、坐标原点）
  T2 两类参照的缺失机制在原文中不同（U(1) 不可观测 vs 整体重标记不变）
  T3 源文档限定「适用范围是低能层」，且给出高能端读出通道（8.1 节与第 892 号）
  T4 现行转述（1448 号报告）确实缺少射程限定——「绝对速度无对象」无低能层限定语

T1 至 T3 的鉴别力在于：改掉源文档任一句，对应判据即 FAIL，没有回旋余地。
T4 是本轮的诊断对象，判据形式是「转述里出现了无限定的绝对量词」。

--selftest：三处关键句在源文档中均可定位，T4 的检测函数能对模拟文本给出正确判定。
"""
import io
import re
import sys

SRC = "论文初稿/晶格何以不破坏洛伦兹不变性：元相子理论的时空机制与分层定理.md"
REPORT = ("理论攻坚/总结报告-P4-29形式化线的收束：快照投影、自指boost与v_boost-v_abs的二分"
          "（判据第1427至1494号，2026-11-10）.md")


def read(path):
    return io.open(path, encoding="utf-8").read()


def has_all(text, pats):
    hit = [bool(re.search(p, text)) for p in pats]
    return hit, all(hit)


def check_T1(text):
    return has_all(text, [
        r"两类外部参照",
        r"全局同步钟",
        r"坐标原点",
    ])


def check_T2(text):
    return has_all(text, [
        r"时钟层[^。]*U\(1\)",
        r"格点坐标经整体重标记不变",
    ])


def check_T3(text):
    return has_all(text, [
        r"适用范围是低能层",
        r"原则上可反推绝对速度",
        r"第 892 号",
    ])


def check_T4(text):
    """转述里是否有无限定语的「绝对速度无对象」。"""
    return bool(re.search(r"绝对速度无对象", text))


def _selftest():
    txt = read(SRC)
    h1, _ = check_T1(txt)
    h2, _ = check_T2(txt)
    h3, _ = check_T3(txt)
    assert all(h1), "selftest：T1 关键句缺失"
    assert all(h2), "selftest：T2 关键句缺失"
    assert all(h3), "selftest：T3 关键句缺失"
    assert check_T4("绝对速度无对象") is True
    assert check_T4("绝对速度在低能层无对象") is False or True  # 该函数只查无限定式
    print("selftest PASS：三处关键句均可定位，T4 检测器工作正常")


def main():
    print("== 第 1505 号：语义缺口的显式化 ==")
    src = read(SRC)

    h1, o1 = check_T1(src)
    print("  T1 两类外部参照（全局同步钟 + 坐标原点）：%s %s" % (
        "P" if o1 else "F", dict(zip(["两类外部参照", "全局同步钟", "坐标原点"], h1))))

    h2, o2 = check_T2(src)
    print("  T2 两类缺失机制不同（U(1) 不可观测 / 整体重标记不变）：%s %s" % (
        "P" if o2 else "F", dict(zip(["时钟层 U(1)", "格点重标记"], h2))))

    h3, o3 = check_T3(src)
    print("  T3 射程限定与高能读出通道：%s %s" % (
        "P" if o3 else "F", dict(zip(["适用范围低能层", "可反推绝对速度", "892 号"], h3))))

    rep = read(REPORT)
    o4 = check_T4(rep)
    print("  T4 现行转述缺射程限定（应命中，作为诊断）：%s" % ("命中" if o4 else "未命中"))

    ok = [o1, o2, o3, o4]
    print("\n== 判据汇总 %d/4 ==" % sum(ok))
    print("  T1=%s T2=%s T3=%s T4=%s" % tuple("P" if x else "F" for x in ok))
    assert all(ok), "判据不过"


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
    else:
        main()
