"""Download manifest of the TCGA slides of a cohort, and the links the cohort files expect.

The TCGA cohorts name each slide by its file name on the GDC data portal without ``.svs``.
``manifest`` asks the GDC API (https://api.gdc.cancer.gov) for the file of every slide of a
label table and writes a manifest for the GDC Data Transfer Tool (``gdc-client``), which
downloads each file to ``<download dir>/<file id>/<file name>``. ``link`` then links every
downloaded slide as ``<slides dir>/<slide id>.svs``, the layout of the cohort files
(``${IXTLI_DATA}/tcga_brca/slides/{slide_id}.svs``). Only the standard library is used.

Usage::

    python scripts/download_tcga.py manifest cohorts/tcga_brca_er/labels.csv tcga_brca_manifest.txt
    gdc-client download -m tcga_brca_manifest.txt -d "$IXTLI_DATA/tcga_brca/gdc"
    python scripts/download_tcga.py link "$IXTLI_DATA/tcga_brca/gdc" "$IXTLI_DATA/tcga_brca/slides"

The same for TCGA-RCC with ``cohorts/tcga_rcc/labels.csv`` and ``$IXTLI_DATA/tcga_rcc``.
"""
import argparse
import csv
import json
import os
import sys
import urllib.request

API = 'https://api.gdc.cancer.gov/files'
FIELDS = ['file_id', 'file_name', 'md5sum', 'file_size', 'state']
BATCH = 200


def slide_ids(labels):
    with open(labels, newline='') as f:
        return [row['slide_id'] for row in csv.DictReader(f)]


def query(names):
    """GDC records of the files named ``names``."""
    body = json.dumps({'filters': {'op': 'in', 'content': {'field': 'file_name', 'value': names}},
                       'fields': ','.join(FIELDS), 'format': 'JSON', 'size': str(len(names))}).encode()
    request = urllib.request.Request(API, data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)['data']['hits']


def manifest(args):
    names = [f'{s}.svs' for s in slide_ids(args.labels)]
    hits = []
    for i in range(0, len(names), BATCH):
        hits += query(names[i:i + BATCH])
    found = {h['file_name'] for h in hits}
    missing = [n for n in names if n not in found]
    with open(args.out, 'w') as f:
        f.write('id\tfilename\tmd5\tsize\tstate\n')
        for h in sorted(hits, key=lambda h: h['file_name']):
            f.write(f"{h['file_id']}\t{h['file_name']}\t{h['md5sum']}\t{h['file_size']}\t{h['state']}\n")
    size = sum(int(h['file_size']) for h in hits) / 1e12
    print(f'{len(hits)} of {len(names)} slides, {size:.2f} TB -> {args.out}')
    for n in missing:
        print(f'not found on the GDC: {n}', file=sys.stderr)


def link(args):
    os.makedirs(args.slides, exist_ok=True)
    n = 0
    for root, _, files in os.walk(args.downloads):
        for name in files:
            if not name.endswith('.svs'):
                continue
            target = os.path.join(args.slides, name)
            if not os.path.lexists(target):
                os.symlink(os.path.abspath(os.path.join(root, name)), target)
            n += 1
    print(f'{n} slides linked in {args.slides}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    m = sub.add_parser('manifest', help='write a gdc-client manifest for the slides of a label table')
    m.add_argument('labels', help='label table with a slide_id column')
    m.add_argument('out', help='manifest to write')
    m.set_defaults(run=manifest)
    k = sub.add_parser('link', help='link the downloaded slides as <slides>/<slide id>.svs')
    k.add_argument('downloads', help='download directory of gdc-client')
    k.add_argument('slides', help='directory of the links')
    k.set_defaults(run=link)
    args = p.parse_args(argv)
    args.run(args)


if __name__ == '__main__':
    main()
