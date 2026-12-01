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
    if task=='basic_arithmetic':
        p=p.replace(',','').replace('−','-')
        if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\d+/\d+)',p):return False
        try:return Fraction(p)==Fraction(gold)
        except (ValueError,ZeroDivisionError):return False
    raise ValueError(task)
