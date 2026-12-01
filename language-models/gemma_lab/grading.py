"""Fixed answer extraction and exact task scoring. No LLM judge."""
import re
from fractions import Fraction

def final_answer(text,thinking):
    if thinking:
        if '</think>' not in text:return None
        text=text.rsplit('</think>',1)[-1]
    # One final line, shared instruction for both task families. Never credit
    # numbers/colors in unfinished reasoning or search for the gold in prose.
    matches=re.findall(r'(?im)^\s*FINAL\s*:\s*(.*?)\s*$',text)
    if not matches:return None
    return matches[-1].strip().rstrip('.').strip()

def correct(prediction,gold,task):
    if prediction is None:return False
    p=prediction.strip()
    if task=='color_cube_rotation':return p.lower()==gold.lower()
    if task in ('basic_arithmetic','gsm8k'):
        p=p.replace(',','').replace('−','-')
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)',p):return False
        try:return Fraction(p)==Fraction(gold)
        except (ValueError,ZeroDivisionError):return False
    raise ValueError(task)


def content_answer(text, task):
    """Gold-independent, explicit final answers; never scan reasoning for a match.

    Accommodates markdown, boxed answers and a bare last answer line. An invalid
    explicit answer remains invalid; do not fall back to an earlier correct one.
    """
    clean = text.replace('**','').replace('`','').strip()
    explicit = re.findall(r'(?im)^\s*(?:FINAL(?: ANSWER)?|(?:THE )?(?:FINAL )?ANSWER(?: IS)?)\s*[:=]\s*(.*?)\s*$',clean)
    if explicit:
        result = explicit[-1]
    else:
        boxes = re.findall(r'\\boxed\{([^{}]*)\}', clean)
        if boxes:
            result = boxes[-1]
        else:
            result = clean.splitlines()[-1] if clean else ''
    result = re.sub(r'(?i)^(?:the\s+)?(?:final\s+)?answer\s+is\s*[:=]?\s*','',result.strip())
    result = result.strip().rstrip('.').strip().strip('$').strip()
    box = re.fullmatch(r'\\boxed\{([^{}]*)\}',result)
    if box:
        result = box[1].strip()
    if task == 'color_cube_rotation':
        return result if re.fullmatch(r'[A-Za-z]+',result) else None
    result = result.replace(',','').replace('−','-')
    number = r'[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)'
    if re.fullmatch(number,result):return result
    # A stated quantity may include units; multiple alternative answers are invalid.
    units = r'(?:dollars?|cents?|days?|hours?|minutes?|seconds?|years?|months?|weeks?|miles?|feet|foot|inches|meters?|kilometers?|pounds?|kg|kilograms?|liters?|gallons?|percent|%)'
    quantity = re.fullmatch('('+number+r')\s*'+units,result,re.IGNORECASE)
    return quantity[1] if quantity else None
