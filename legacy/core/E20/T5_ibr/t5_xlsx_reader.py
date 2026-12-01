"""Minimal read-only OOXML table reader for stock ANDES cases, no openpyxl.
Does not extract files or evaluate formulae. Rejects formula cells and external relationships.
"""
from __future__ import annotations
from pathlib import PurePosixPath
import zipfile
import xml.etree.ElementTree as ET

NS = {'m': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
      'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}

def column_index(ref):
    out = 0
    for c in ref:
        if not c.isalpha():
            break
        out = out * 26 + ord(c.upper()) - 64
    return out - 1

def read_tables(path):
    tables = {}
    with zipfile.ZipFile(path) as z:
        shared = []
        if 'xl/sharedStrings.xml' in z.namelist():
            root = ET.fromstring(z.read('xl/sharedStrings.xml'))
            shared = [''.join(e.itertext()) for e in root]
        relroot = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
        relations = {}
        for rel in relroot:
            if rel.attrib.get('TargetMode') == 'External':
                raise ValueError('External workbook relationship is not allowed')
            target = rel.attrib['Target']
            target = target.lstrip('/') if target.startswith('/') else str(PurePosixPath('xl') / target)
            if '..' in PurePosixPath(target).parts:
                raise ValueError('Unexpected workbook path traversal')
            relations[rel.attrib['Id']] = target
        workbook = ET.fromstring(z.read('xl/workbook.xml'))
        for sheet in workbook.find('m:sheets', NS):
            name = sheet.attrib['name']
            target = relations[sheet.attrib['{' + NS['r'] + '}id']]
            root = ET.fromstring(z.read(target))
            rows = []
            for row in root.findall('m:sheetData/m:row', NS):
                values = {}
                for cell in row:
                    if cell.find('m:f', NS) is not None:
                        raise ValueError('Formula cells are not accepted in fixed case data')
                    i = column_index(cell.attrib['r'])
                    kind = cell.attrib.get('t')
                    v = cell.find('m:v', NS)
                    if kind == 'inlineStr':
                        node = cell.find('m:is', NS)
                        value = ''.join(node.itertext()) if node is not None else ''
                    elif v is None or v.text is None:
                        continue
                    elif kind == 's':
                        value = shared[int(v.text)]
                    elif kind in ('str', 'e'):
                        value = v.text
                    else:
                        number = float(v.text)
                        value = int(number) if number.is_integer() else number
                    values[i] = value
                if values:
                    rows.append(values)
            if not rows:
                continue
            headers = {i: str(v) for i, v in rows[0].items()}
            tables[name] = [{headers[i]: v for i, v in row.items()
                             if i in headers and v is not None and v != ''}
                            for row in rows[1:]]
    return tables
