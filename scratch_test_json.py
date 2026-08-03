import json
import re

def _parse_json(raw: str, fallback: dict) -> dict:
    # Try to find a JSON block enclosed in markdown backticks
    match = re.search(r"```(?:json)?(.*?)```", raw, re.DOTALL)
    if match:
        cleaned = match.group(1).strip()
    else:
        # Fallback: extract substring from first { or [ to last } or ]
        cleaned = raw.strip()
        start_idx = [i for i in [cleaned.find('{'), cleaned.find('[')] if i != -1]
        end_idx = [i for i in [cleaned.rfind('}'), cleaned.rfind(']')] if i != -1]
        
        if start_idx and end_idx:
            start = min(start_idx)
            end = max(end_idx)
            cleaned = cleaned[start:end+1].strip()

    try:
        return json.loads(cleaned)
    except Exception as e:
        return fallback

raw = """Here is the response:
```json
{
  "overall_score": 90
}
```
"""

raw2 = """Here is the response:
{
  "overall_score": 90
}
Have a good day!"""

print('Markdown:', _parse_json(raw, {}))
print('No markdown, with prefix/suffix:', _parse_json(raw2, {}))

raw3 = """[{"change": "hi"}]"""
print('Array:', _parse_json(raw3, {}))

raw4 = """Just text, no json"""
print('Text only:', _parse_json(raw4, {"fallback": True}))
