import re

def to_roman(n):
    numerals = {
        'M': 1000,
        'CM': 900,
        'D': 500,
        'CD': 400,
        'C': 100,
        'XC': 90,
        'L': 50,
        'XL': 40,
        'X': 10,
        'IX': 9,
        'V': 5,
        'IV': 4,
        'I': 1,
    }
    result = ""
    for symbol,value in numerals.items():
        while n >= value:
            result += symbol
            n -= value
    return result

def rewrite_query(question):
    numbers = re.findall(r"(\d+)(?:st|nd|rd|th)\s+(?:amendment|article)",question,re.IGNORECASE) + re.findall(r"(?:article|amendment)\s+(\d+)",question,re.IGNORECASE)

    extra_terms = []
    for number in numbers:
        roman = to_roman(int(number))
        extra_terms.append("Article " + roman)

    if not extra_terms:
        return question

    return question + " " + " ".join(extra_terms)
