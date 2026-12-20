"""Extracts and compares final answers of MATH solutions (from Munkhbat et al., 2025).

The original code uses a different answer extraction per model, which we keep.
"""
import ast
import re

import regex


def _fix_fracs(string):
    """\\frac12 -> \\frac{1}{2}, \\frac1{72} -> \\frac{1}{72}"""
    head, *parts = string.split("\\frac")
    out = head
    for part in parts:
        out += "\\frac"
        if part.startswith("{"):
            out += part
        elif len(part) < 2:
            return string
        elif part[1] == "{":
            out += "{" + part[0] + "}" + part[1:]
        else:
            out += "{" + part[0] + "}{" + part[1] + "}" + part[2:]
    return out


def _fix_a_slash_b(string):
    """3/4 -> \\frac{3}{4}"""
    if string.count("/") != 1:
        return string
    a, b = string.split("/")
    try:
        a = a if "sqrt" in a else int(a)
        b = b if "sqrt" in b else int(b)
    except ValueError:
        return string
    return f"\\frac{{{a}}}{{{b}}}" if string == f"{a}/{b}" else string


def _add_braces(string, command):
    """\\sqrt3 -> \\sqrt{3}"""
    string = re.sub(rf"\\{command}(-?[0-9.a-zA-Z]+)", rf"\\{command}{{\1}}", string)
    return re.sub(rf"\\{command}\s+(\w+)$", rf"\\{command}{{\1}}", string)


def normalize(string):
    string = string.strip().replace("\n", "").rstrip(".").replace("\\!", "")
    if string.startswith("\\text{") and string.endswith("}"):
        string = string.split("{", 1)[1][:-1]
    for old in ("tfrac", "dfrac", "cfrac"):
        string = string.replace(old, "frac")
    string = string.replace("\\left", "").replace("\\right", "")

    # units and degrees
    without_unit = re.sub(r"\\text{.*?}$", "", string).strip()
    if without_unit:
        string = without_unit
    string = string.replace("^{\\circ}", "").strip().replace("^\\circ", "").strip()
    string = regex.sub(r"\{(c|m)?m\}(\^(2|3))?", "", string).strip()
    string = regex.sub(r"p\.m\.$", "", string).strip()
    string = regex.sub(r"(\d)\s*t$", r"\1", string).strip()

    for old, new in (("\\$", ""), ("$", ""), ("x\\in", ""), ("\\%", "%"), (" .", " 0."), ("{.", "{0."),
                     ("\\cdot", ""), ("infinity", "\\infty")):
        string = string.replace(old, new)
    if "\\infty" not in string:
        string = string.replace("inf", "\\infty")
    string = string.replace("\\mathbf", "").replace("\\mathrm", "")
    string = re.sub(r"\\mbox{.*?}", "", string)
    if "j" in string and "i" not in string:
        string = string.replace("j", "i")

    # 3.000 -> 3
    string = re.sub(r"(\d+)\.0+([^\d])", r"\1\2", string)
    string = re.sub(r"(\d+)\.0+$", r"\1", string)
    if not string:
        return string
    if string[0] == ".":
        string = "0" + string

    string = _add_braces(_add_braces(string, "sqrt"), "tan").replace(" ", "")
    string = _fix_a_slash_b(_fix_fracs(string))
    return regex.sub(r"(\\|,|\.)+$", "", string)


def _boxed_answers(text):
    answers = []
    for piece in text.split("boxed{")[1:]:
        depth = 0
        for i, char in enumerate(piece):
            depth += (char == "{") - (char == "}")
            if depth < 0:
                answers.append(piece[: i + 1] if piece[i + 1 : i + 2] == "%" else piece[:i])
                break
    return answers


def _fraction_to_decimal(string):
    string = string.replace("\\frac", "")
    negative = string.startswith("-")
    parts = string[negative:].strip("{}").split("}{")
    if len(parts) != 2 or not all(re.fullmatch(r"-?\d+", p) for p in parts) or int(parts[1]) == 0:
        return None
    value = int(parts[0]) / int(parts[1])
    return str(-value if negative else value)


def _candidates_llama(text):
    if "boxed" in text:
        return _boxed_answers(text)
    if "answer is" in text:
        answer = text.split("answer is")[-1].strip()
        words = answer.split()
        if len(words) > 1 and words[0].replace(",", "").replace(".", "").isdigit() and words[1][0].isalpha():
            return [words[0]]
        return [answer]
    return re.findall(r"-?\d*\.?\d+", text.replace(",", ""))[-1:]


def _candidates_qwen(text):
    if "boxed" in text:
        return _boxed_answers(text)
    if "answer is" in text:
        answer = text.split("answer is")[-1].strip()
        answer = answer.split(".\n")[0].strip().split(". ")[0].strip()
        return answer.split(" or ")
    return next(([word] for word in reversed(text.split()) if re.search(r"\d", word)), [text])


def _clean_qwen(answer, question):
    """Removes phrases, markdown, units and thousands separators around the answer."""
    answer = answer.replace("\\$", "").replace("$", "").split("is")[-1].strip()
    answer = re.sub(r"\\\((.*?)\\\)", r"\1", answer)
    answer = re.sub(r"\*\*(.*?)\*\*", r"\1", answer).strip("*")
    choices = re.findall(r"\(([A-Za-z])\)", answer)
    if choices:
        answer = choices[-1]

    words = answer.split()
    if len(words) > 1 and all(re.match(r"^[A-Za-z']+$", word) for word in words[:-1]):
        answer = words[-1]
    words = answer.split()
    if len(words) > 1 and words[-1].isalpha():
        if re.search(r"\d", words[-2]):
            answer = " ".join(words[:-1])
        elif len(words) > 2 and re.search(r"\d", words[-3]):
            answer = " ".join(words[:-2])

    if "in the form" not in question:
        answer = answer.split("=")[-1].strip()
    if "separated by commas" not in question and not re.search(r"\(\d+,\d+\)", answer):
        answer = re.sub(r"-?\d{1,3}(?:,\d{3})*(?:\.\d+)?", lambda m: m.group().replace(",", ""), answer)
    answer = answer.rstrip("%").rstrip("°").split(" \\in ")[-1].strip()
    if re.match(r"^-?\d+\.\d+$", answer):
        answer = answer.rstrip("0").rstrip(".")
    return answer


def extract_answers(question, text, model_name):
    """All accepted forms of the final answer in `text`. For questions that ask for several values
    "separated by commas", each form is itself a list of values."""
    qwen = {"qwen2.5-3b-instruct": True, "llama-3.2-3b-instruct": False}[model_name]
    candidates = _candidates_qwen(text) if qwen else _candidates_llama(text)
    candidates = [c.strip().lstrip(":").rstrip(".").rstrip("/") for c in candidates]
    if qwen:
        candidates = [_clean_qwen(c, question) for c in candidates]
    candidates = [normalize(c) for c in candidates]

    answers = []
    if "separated by commas" in question:
        for candidate in candidates:
            values = [v.strip() for v in re.sub(r"[()\[\]]", "", candidate).split(",")]
            decimals = [_fraction_to_decimal(v) if "frac" in v else None for v in values]
            answers.append(values)
            if any(decimals):
                answers.append([d or v for d, v in zip(decimals, values)])
        return answers
    for candidate in candidates:
        for value in regex.split(r"\\text\{\s*and\s*\}", candidate):
            answers.append(value.strip())
            decimal = _fraction_to_decimal(value.strip()) if "frac" in value else None
            if decimal:
                answers.append(decimal)
    return sorted(set(answers))


def is_correct(question, label, answer):
    """True if any accepted form of the answer matches the label (both as returned by extract_answers)."""
    label, answer = (ast.literal_eval(x) if isinstance(x, str) else x for x in (label, answer))
    if "separated by commas" in question:
        return bool({frozenset(a) for a in answer} & {frozenset(l) for l in label})
    return bool(set(answer) & set(label))
