"""Attach portable external media links to the exported workbook."""
import json
import re
import sys
from html import escape
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

paired = '--paired' in sys.argv
book = Path('Listening Evaluation - Prior A-B.xlsx' if paired else 'Listening Evaluation.xlsx')
rows = json.loads(Path('runs.json').read_text())
rels_name = 'xl/worksheets/_rels/sheet1.xml.rels'
rspace = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
links, rels = [], []
for row, run in enumerate(rows, 8):
    audio = f'audio/{run["run"]}.mp3'
    midi = run['midi']
    media = [('K',audio),('L',f'prior-on/{audio}'),('M',midi),('N',f'prior-on/{midi}')] if paired else [('L',audio),('M',midi)]
    for column, target in media:
        assert Path(target).is_file()
        token = f'rId{len(rels)+1}'
        links.append(f'<hyperlink ref="{column}{row}" r:id="{token}"/>')
        rels.append(f'<Relationship Id="{token}" Type="{rspace}/hyperlink" '
                    f'Target="{escape(target,quote=True)}" TargetMode="External"/>')

with ZipFile(book) as source:
    assert rels_name not in source.namelist()
    payloads = {name:source.read(name) for name in source.namelist()}
sheet_name='xl/worksheets/sheet1.xml'
sheet = payloads[sheet_name].decode()
assert '<hyperlinks' not in sheet
prefix = re.search(r'<([\w]+:)?worksheet\b', sheet).group(1) or ''
position = re.search(rf'<{prefix}(?:printOptions|pageMargins|pageSetup|headerFooter|drawing|legacyDrawing|tableParts|extLst)\b|</{prefix}worksheet>',sheet)
assert position
at=position.start()
sheet=sheet[:at]+f'<{prefix}hyperlinks xmlns:r="{rspace}">'+''.join(
    link.replace('<hyperlink', f'<{prefix}hyperlink', 1) for link in links)+f'</{prefix}hyperlinks>'+sheet[at:]
payloads[sheet_name]=sheet.encode()
payloads[rels_name]=('<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                     +''.join(rels)+'</Relationships>').encode()
replacement=book.with_suffix('.tmp')
with ZipFile(replacement,'w',compression=ZIP_DEFLATED) as out:
    for name,body in payloads.items():
        out.writestr(name,body)
replacement.replace(book)
