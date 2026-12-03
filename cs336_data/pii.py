"""Mask common email, US phone and IPv4 formats in plain text."""

import re


_EMAIL = re.compile(
    r"(?<![\w.+-])[\w!#$%&'*+/=?^`{|}~-]+(?:\.[\w!#$%&'*+/=?^`{|}~-]+)*@"
    r"(?:[\w](?:[\w-]*[\w])?\.)+[^\W\d_]{2,63}(?![\w-]|\.[\w-])"
)
_PHONE_SEPARATOR = r"[ \t]*[-.]?[ \t]*"
_PHONE = re.compile(
    rf"(?<![\w+])(?:\+?1{_PHONE_SEPARATOR})?(?:\([0-9]{{3}}\)|[0-9]{{3}})"
    rf"{_PHONE_SEPARATOR}[0-9]{{3}}{_PHONE_SEPARATOR}[0-9]{{4}}(?!\w)"
)
_IPV4 = re.compile(r"(?<![\w.])(?:[0-9]{1,3}\.){3}[0-9]{1,3}(?!\w|\.[0-9])")


def mask_emails(text: str) -> tuple[str, int]:
    return _EMAIL.subn("|||EMAIL_ADDRESS|||", text)


def mask_phone_numbers(text: str) -> tuple[str, int]:
    return _PHONE.subn("|||PHONE_NUMBER|||", text)


def mask_ips(text: str) -> tuple[str, int]:
    masked = 0

    def replace_ipv4(match: re.Match[str]) -> str:
        nonlocal masked
        candidate = match[0]
        if any(int(octet) > 255 for octet in candidate.split(".")):
            return candidate
        masked += 1
        return "|||IP_ADDRESS|||"

    return _IPV4.sub(replace_ipv4, text), masked
