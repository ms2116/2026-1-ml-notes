"""14개 챕터 PDF를 일괄로 텍스트/이미지 추출"""
import pypdfium2 as pdfium
from pathlib import Path

ROOT = Path(r'C:\Users\ms211\2026_1_class_lecture\기계학습개론')
PDF_DIR = ROOT / '강의자료'
OUT_DIR = ROOT / '강의자료정리'

CHAPTERS = [
    ('1_기계학습이란.pdf',                '01_기계학습이란'),
    ('2_기계학습 개요.pdf',                '02_기계학습_개요'),
    ('3_기계학습 개요-2.pdf',              '03_기계학습_개요-2'),
    ('4_기계학습 개요-3.pdf',              '04_기계학습_개요-3'),
    ('5_기계학습 프로젝트.pdf',            '05_기계학습_프로젝트'),
    ('6_회귀-1.pdf',                       '06_회귀-1'),
    ('7_회귀-2.pdf',                       '07_회귀-2'),
    ('8_회귀-3.pdf',                       '08_회귀-3'),
    ('9_의사결정트리.pdf',                 '09_의사결정트리'),
    ('10_앙상블.pdf',                      '10_앙상블'),
    ('11_SVM.pdf',                         '11_SVM'),
    ('12_clustering.pdf',                  '12_clustering'),
    ('13_dimensionality reduction.pdf',    '13_dimensionality_reduction'),
    ('14. genetic algorithm.pdf',          '14_genetic_algorithm'),
]

(OUT_DIR / '_global').mkdir(parents=True, exist_ok=True)

for pdf_name, folder_name in CHAPTERS:
    pdf_path = PDF_DIR / pdf_name
    if not pdf_path.exists():
        print(f'[SKIP] not found: {pdf_path}')
        continue

    folder = OUT_DIR / folder_name
    raw_dir = folder / 'images' / 'raw'
    key_dir = folder / 'images' / 'key'
    text_dir = folder / 'text'
    raw_dir.mkdir(parents=True, exist_ok=True)
    key_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)

    pdf = pdfium.PdfDocument(str(pdf_path))
    print(f'[{folder_name}] {len(pdf)} pages')

    for i, page in enumerate(pdf):
        n = i + 1
        txt = page.get_textpage().get_text_range()
        (text_dir / f'page_{n:02d}.txt').write_text(txt, encoding='utf-8')

        bitmap = page.render(scale=2.0)
        bitmap.to_pil().save(raw_dir / f'page_{n:02d}.png')

print('done')
