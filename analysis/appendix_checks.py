"""Answer-checking audit and evaluation noise (Appendix F)."""
import ast
import re

from common import LLAMA, QWEN, REPO, is_correct, load_run, load_samples, truncated


def simplify(answer):
    for old, new in [("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("^{\\circ}", ""), ("^\\circ", ""), ("\\%", "")]:
        answer = answer.replace(old, new)
    for latex in ("\\left", "\\right", "\\!", "\\,", "\\(", "\\)", "$", "%", "\\displaystyle"):
        answer = answer.replace(latex, "")
    answer = re.sub(r"\\(?:text|mbox)\{([^}]*)\}", r"\1", answer)
    return re.sub(r"^[a-zA-Z]\s*=\s*", "", answer.strip()).strip().rstrip(".").replace(" ", "")


def number(answer):
    fraction = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", answer)
    try:
        if fraction:
            return int(fraction[1] + "1") * int(fraction[2]) / int(fraction[3])
        return float(answer.replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None


def lenient_match(label, answer):
    """Match after removing LaTeX commands, units and thousands separators."""
    label, answer = ({simplify(v) for x in ast.literal_eval(s) for v in (x if isinstance(x, list) else [x])}
                     for s in (label, answer))
    numbers = [{number(v) for v in values} - {None} for values in (label, answer)]
    return bool(label & answer) or any(abs(a - b) < 1e-6 for a in numbers[0] for b in numbers[1])


samples = list(load_samples(REPO / "data/generations" / QWEN / "1024"))
missed = sum(not is_correct(s["input"], s["label"], s["answer"]) and not truncated(s["token_count"], 1024)
             and lenient_match(s["label"], s["answer"]) for s in samples)
print(f"formatting-related misses: {missed} of {len(samples)} samples ({100 * missed / len(samples):.1f}%)")

for run in ("baseline", "shortest"):
    a, b = load_run(LLAMA, run, "math500"), load_run(LLAMA, f"{run}_e2048", "math500")
    fit = [i for i in a if not truncated(a[i][2], 1024) and not truncated(b[i][2], 1024)]
    print(f"{run}: correctness changed on {sum(a[i][1] != b[i][1] for i in fit)} of {len(fit)} problems")
