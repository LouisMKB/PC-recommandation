import re

def clean_tags(tags: str) -> str:
    if not isinstance(tags, str):
        return ""

    tags = tags.replace('&', ' ')
    tags = re.sub(r"'", '-', tags)
    tags = re.sub(r'\(.*?\)', lambda m: ' ' + m.group(0)[1:-1] + ' ', tags)
    tags = re.sub(r'(\b\w+\s\w+\b)', lambda m: m.group(0).replace(' ', '-'), tags)
    tags = re.sub(r'\s+', '-', tags)

    tags = tags.replace(',', ' ')
    tags = tags.lower()

    return tags
