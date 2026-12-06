// Build a Word guide from docs/guide/guide_<lang>.md. Numbers: {{Macro}} -> value from paper/journal/generated/numbers.tex.
// usage: node tools/make_guide_docx.js <in.md> <out.docx> <lang en|bn>   (NO_TOC=1: no cover page or contents, for short documents)
const fs = require('fs'), path = require('path');
const D = require(process.env.DOCX_MODULE || 'docx');
const { Document, Packer, Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, ShadingType,
  ImageRun, AlignmentType, LevelFormat, BorderStyle, PageBreak, Footer, PageNumber, TableOfContents } = D;
const [inp, out, lang] = process.argv.slice(2);
const ROOT = path.resolve(__dirname, '..');
const nums = {};
for (const l of fs.readFileSync(path.join(ROOT, 'paper/journal/generated/numbers.tex'), 'utf8').split('\n')) {
  const m = l.match(/^\\newcommand\{\\([A-Za-z]+)\}\{(.*?)\}%/); if (m) nums[m[1]] = m[2].replace(/\{,\}/g, ',');
}
const BN_DIGITS = '০১২৩৪৫৬৭৮৯';
const sub = (t) => t.replace(/\{\{([A-Za-z]+)\}\}/g, (_, k) => { if (!(k in nums)) throw new Error('unknown macro ' + k); return nums[k]; });
const FONT = lang === 'bn' ? { ascii: 'Nirmala UI', hAnsi: 'Nirmala UI', cs: 'Nirmala UI', eastAsia: 'Nirmala UI' } : 'Calibri';
const HFONT = lang === 'bn' ? FONT : 'Calibri';
const W = 9360; // content width DXA (A4 with 1 inch margins ~ 9026; use letter? A4: 11906-2*1440=9026)
const CW = 9026;
function runs(text, opts = {}) {
  const parts = sub(text).split(/(\*\*[^*]+\*\*)/);
  return parts.filter(Boolean).map(p => p.startsWith('**') ? new TextRun({ text: p.slice(2, -2), bold: true, font: FONT, ...opts })
                                                          : new TextRun({ text: p, font: FONT, ...opts }));
}
const lines = fs.readFileSync(inp, 'utf8').split('\n');
const meta = []; const body = [];
let i = 0;
let inst = 0, inNum = false;
const border = { style: BorderStyle.SINGLE, size: 4, color: 'B0B7C3' };
const borders = { top: border, bottom: border, left: border, right: border };
while (i < lines.length) {
  let l = lines[i];
  if (l.startsWith('% ')) { meta.push(sub(l.slice(2))); i++; continue; }
  if (!l.trim()) { i++; continue; }
  if (!/^\d+\. /.test(l)) inNum = false;
  if (l.startsWith('# ')) { body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(l.slice(2)), pageBreakBefore: body.length > 0 })); i++; continue; }
  if (l.startsWith('## ')) { body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(l.slice(3)) })); i++; continue; }
  if (l.startsWith('```')) {
    i++; while (i < lines.length && !lines[i].startsWith('```')) {
      body.push(new Paragraph({ shading: { type: ShadingType.CLEAR, fill: 'F2F4F7' }, spacing: { after: 0 },
        children: [new TextRun({ text: lines[i], font: 'Consolas', size: 19 })] })); i++; }
    i++; body.push(new Paragraph({ children: [] })); continue;
  }
  if (l.startsWith('> ')) {
    body.push(new Paragraph({ shading: { type: ShadingType.CLEAR, fill: 'E8F1FB' }, border: { left: { style: BorderStyle.SINGLE, size: 18, color: '2B6CB0', space: 8 } },
      spacing: { before: 120, after: 160 }, indent: { left: 200 }, children: runs(l.slice(2)) })); i++; continue;
  }
  const img = l.match(/^!\[([^\]]+)\]\((.*)\)$/);
  if (img) {
    const f = path.join(ROOT, 'results/v2/figures', img[1]);
    const buf = fs.readFileSync(f);
    const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);
    let tw = 560, th = Math.round(tw * h / w); if (th > 330) { th = 330; tw = Math.round(th * w / h); }
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, children: [new ImageRun({ type: 'png', data: buf, transformation: { width: tw, height: th } })] }));
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200 }, children: runs(img[2], { italics: true, size: 19, color: '444444' }) }));
    i++; continue;
  }
  if (l.startsWith('|')) {
    const rows = [];
    while (i < lines.length && lines[i].startsWith('|')) {
      const cells = lines[i].trim().replace(/^\||\|$/g, '').split('|').map(c => c.trim());
      if (!cells.every(c => /^-+$/.test(c))) rows.push(cells); i++;
    }
    const n = rows[0].length;
    const widths = n === 2 ? [Math.round(CW * 0.32), CW - Math.round(CW * 0.32)] : (n === 3 && process.env.NO_TOC ? [Math.round(CW * 0.17), Math.round(CW * 0.31), 0] : Array(n).fill(Math.floor(CW / n)));
    widths[n - 1] = CW - widths.slice(0, -1).reduce((a, b) => a + b, 0);
    body.push(new Table({ width: { size: CW, type: WidthType.DXA }, columnWidths: widths,
      rows: rows.map((r, ri) => new TableRow({ tableHeader: ri === 0, children: r.map((c, ci) => new TableCell({ borders, width: { size: widths[ci], type: WidthType.DXA },
        shading: ri === 0 ? { type: ShadingType.CLEAR, fill: '1F3A5F' } : (ri % 2 === 0 ? { type: ShadingType.CLEAR, fill: 'F5F7FA' } : undefined),
        margins: { top: 60, bottom: 60, left: 100, right: 100 },
        children: [new Paragraph({ children: runs(c, ri === 0 ? { bold: true, color: 'FFFFFF', size: process.env.NO_TOC ? 18 : 20 } : { size: process.env.NO_TOC ? 18 : 20 }) })] })) })) }));
    body.push(new Paragraph({ children: [], spacing: { after: 120 } }));
    continue;
  }
  if (/^- /.test(l)) {
    let t = l.slice(2); while (lines[i + 1] && /^  +\S/.test(lines[i + 1]) && !/^\s*- /.test(lines[i + 1])) { t += ' ' + lines[i + 1].trim(); i++; }
    inNum = false;
    body.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, children: runs(t) })); i++; continue; }
  const num = l.match(/^(\d+)\. (.*)$/);
  if (num) {
    // restart numbering per list: use a fresh instance when the previous block was not a numbered item
    if (!inNum) { inst += 1; inNum = true; }
    let t = num[2]; while (lines[i + 1] && /^   \S/.test(lines[i + 1])) { t += ' ' + lines[i + 1].trim(); i++; }
    body.push(new Paragraph({ numbering: { reference: 'num', level: 0, instance: inst }, children: runs(t) })); i++; continue;
  }
  let t = l; while (lines[i + 1] && lines[i + 1].trim() && !/^(#|\||!\[|- |\d+\. |> |```)/.test(lines[i + 1])) { t += ' ' + lines[i + 1].trim(); i++; }
  body.push(new Paragraph({ spacing: { after: 140, line: 300 }, children: runs(t) })); i++;
}
const tocTitle = lang === 'bn' ? 'সূচিপত্র' : 'Contents';
const cover = [
  new Paragraph({ spacing: { before: 2400, after: 300 }, alignment: AlignmentType.LEFT, children: [new TextRun({ text: meta[0], bold: true, size: 48, color: '1F3A5F', font: HFONT })] }),
  new Paragraph({ border: { bottom: { style: BorderStyle.SINGLE, size: 12, color: '2B6CB0', space: 6 } }, spacing: { after: 400 }, children: [] }),
  new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: meta[1], size: 24, font: FONT })] }),
  new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: meta[2], italics: true, size: 22, color: '555555', font: FONT })] }),
  new Paragraph({ children: [new PageBreak()] }),
  new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: tocTitle, font: HFONT })] }),
  new TableOfContents(tocTitle, { hyperlink: true, headingStyleRange: '1-2' }),
];
const doc = new Document({
  creator: 'Saimoon Al Farshi Oman', title: meta[0], features: { updateFields: true },
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: HFONT, size: 34, bold: true, color: '1F3A5F' }, paragraph: { spacing: { before: 240, after: 200 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true,
        run: { font: HFONT, size: 27, bold: true, color: '2B6CB0' }, paragraph: { spacing: { before: 280, after: 120 }, keepNext: true, outlineLevel: 1 } },
    ] },
  numbering: { config: [
    { reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 270 }, spacing: { after: 80 } } } }] },
    { reference: 'num', levels: [{ level: 0, format: LevelFormat.DECIMAL, text: '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 }, spacing: { after: 80 } } } }] } ] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], size: 18, color: '777777' })] })] }) },
    children: process.env.NO_TOC ? [new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: meta[0], font: HFONT })] }), new Paragraph({ spacing: { after: 60 }, children: [new TextRun({ text: meta[1], size: 20, color: '555555', font: FONT })] }),
      new Paragraph({ spacing: { after: 200 }, children: [new TextRun({ text: meta[2], italics: true, size: 20, color: '555555', font: FONT })] }), ...body] : [...cover, ...body] }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(out, b); console.log('wrote', out); });
