"""28.12: компактна таблиця відкритих угод інфосайту + чип SBR у стилі банерів."""
import os, re
D = os.path.dirname(os.path.abspath(__file__))
JS = open(os.path.join(D, 'infosite/js/app.js'), encoding='utf-8').read()
HTML = open(os.path.join(D, 'infosite/index.html'), encoding='utf-8').read()
CSS = open(os.path.join(D, 'infosite/css/style.css'), encoding='utf-8').read()


def test_open_table_has_11_columns():
    t = HTML[HTML.index('id="pp-open"'):]
    t = t[:t.index('</table>')]
    assert len(re.findall(r'<th[ >]', t)) == 11 and t.count('<col>') == 11
    assert 'colspan="11"' in t and 'Вхід<br>Зараз' in t and '<th>Ціль</th>' not in t
    assert 'colspan="11" class="muted">Відкритих угод немає' in JS


def test_entry_now_and_target_in_pnl():
    r = JS[JS.index('function ppRenderOpen('):]
    r = r[:r.index('var PP_REASON')]
    assert 'pp-ec-e' in r and 'pp-ec-n' in r and 'ppPnlCell(p, ppExh(p))' in r
    assert '"<td>" + ppExh(p)' not in r
    assert 'pp-pnl-tgt' in JS and 'pp-tgt-bar' in JS
    assert '#pp-open .pp-tgt-bar i{' in CSS and '#fde68a 0%,#fbbf24 35%,#f97316 65%,#ef4444 100%' in CSS


def test_state_two_rows_and_ai_last():
    assert 'class="pp-st2"' in JS and 'a.k === "ai"' in JS
    assert 'max-height:calc(2 * 22px)' in CSS and 'text-overflow:ellipsis' in CSS


def test_sbr_chip_uses_banner_style():
    rule = re.search(r'\.sig-show-head \.sig-sbr\{([^}]*)\}', CSS).group(1)
    assert 'font-size' not in rule and 'min-height' not in rule and 'grid-template' not in rule


if __name__ == '__main__':
    for k, f in list(globals().items()):
        if k.startswith('test_'):
            f()
    print('OK')
