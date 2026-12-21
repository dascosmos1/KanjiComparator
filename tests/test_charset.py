from kanji_comparator.data.charset import is_supported, same_class, supported_codes


def code(ch):
    return f'{ord(ch):05x}'


def test_kanji_and_kana_are_supported():
    for ch in '日本語漢字あいうアイウー々𠮟':
        assert is_supported(ch), ch


def test_latin_digits_punctuation_and_radicals_are_not():
    for ch in 'Aa1!。ゝ⺡亻':
        assert not is_supported(ch), ch


def test_lookalikes_share_a_class():
    assert same_class(code('カ'), code('力'))
    assert same_class(code('っ'), code('つ'))
    assert not same_class(code('未'), code('末'))


def test_supported_codes_filters():
    assert supported_codes({code('日'), code('A'), code('あ')}) == {code('日'), code('あ')}
