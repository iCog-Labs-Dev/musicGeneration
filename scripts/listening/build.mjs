import fs from 'node:fs/promises';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const runs = JSON.parse(await fs.readFile('runs.json','utf8'));
const paired = process.argv.includes('--paired');
const shortlist = process.argv.includes('--shortlist');
const expanded = shortlist && runs.length > 2;
const pairs = paired ? JSON.parse(await fs.readFile('prior-on/pairs.json','utf8')) : {};
const wb = Workbook.create();
const detail = wb.worksheets.add('Run configs');
const coverage = wb.worksheets.add('Coverage');
const groups = [['Jazz fusion',12],['Jazz fusion',19],['Progressive rock',12],['Progressive rock',19]];
const meterOrder = ['3/4','4/4','5/4','6/4','7/4','7/8','Mixed'];
const modes = shortlist ? meterOrder.filter(mode=>runs.some(run=>run.mode===mode)) : meterOrder;
const charts = [...new Set(runs.map(r=>r.chart))];
const last = 7+runs.length;
const font = 'Helvetica Neue';

function frame(sheet, title, end, rows) {
  sheet.showGridLines = false;
  sheet.getRange(`B2:${end}${rows}`).format.font = {name:font,size:10,color:'#233B50'};
  sheet.getRange(`B2:${end}${rows}`).format.verticalAlignment = 'center';
  sheet.getRange('A1:A2').format.columnWidth = 2.83203125;
  sheet.getRange('B2').values = [[title]];
  sheet.getRange('B2').format.font = {name:font,size:14,bold:true,color:'#233B50'};
  sheet.getRange(`B2:${end}2`).format.borders = {bottom:{style:'thin',color:'#B7C7D1'}};
  sheet.getRange('B3').values = [[sheet.name]];
}
function heading(sheet, row, values) {
  const band = sheet.getRangeByIndexes(row-1,1,1,values.length);
  band.values = [values];
  band.format = {fill:'#F2F2F2',font:{name:font,size:10,bold:true,color:'#233B50'},
                 horizontalAlignment:'center',verticalAlignment:'center',rowHeight:14};
  sheet.getRange(`A${row}`).values = [['x']];
  sheet.getRange(`A${row}`).format.font = {name:font,size:10,color:'#A7B7C2'};
}
function widths(sheet, values) {
  values.forEach((w,i)=>sheet.getRangeByIndexes(1,i+1,1,1).format.columnWidthPx=w);
}
frame(detail,shortlist && !expanded ? 'Listening shortlist' : paired ? 'Prior-off and prior-on listening evaluation' : 'Listening evaluation run configurations',paired ? 'Y' : 'S',last);
detail.getRange('B5').values = [['Extract the full ZIP and open this workbook beside its audio and MIDI folders.']];
detail.getRange('B6').values = [[paired
  ? 'Compare the two previews at the same volume. Score your preferred take and record any timestamps in Reviewer notes.'
  : 'Listen at a consistent volume. Enter a score from 1 (weak) to 5 (strong), and note a timestamp for specific feedback.']];
if (paired) {
  heading(detail,7,['Run ID','Genre','EDO','Chord variation','Meter set','BPM','Seed','Bars','Music time',
      'Off MP3','On MP3','Off MIDI','On MIDI','Off preview','On preview','Preference','Groove (1–5)','Harmony (1–5)',
      'Overall (1–5)','Reviewer notes','Meter sequence / bar counts','Off SB iterations','On SB iterations','MIDI result']);
  detail.getRange(`B8:Y${last}`).values = runs.map(r=>[
    r.run,r.genre,r.edo,r.chart,r.mode,r.bpm,r.seed,r.bars,r.midi_seconds/86400,
    'Play off','Play on','Open off','Open on',r.audio_seconds/86400,pairs[r.run].audio_seconds/86400,
    null,null,null,null,null,r.form,r.iterations,pairs[r.run].iterations,pairs[r.run].result]);
  detail.getRange(`B8:Y${last}`).format.rowHeight = 14;
  detail.getRange(`J8:J${last}`).setNumberFormat('[m]:ss.0');
  detail.getRange(`O8:P${last}`).setNumberFormat('[m]:ss.0');
  detail.getRange(`K8:N${last}`).format.font = {name:font,size:10,color:'#336B87',underline:'single'};
  detail.getRange(`Q8:U${last}`).format.fill = '#FFF4D6';
  detail.getRange(`Q8:Q${last}`).dataValidation = {rule:{type:'list',values:['Off','On','Tie']}};
  for(const col of ['R','S','T']) detail.dataValidations.add({range:`${col}8:${col}${last}`,rule:{type:'whole',operator:'between',formula1:1,formula2:5}});
  widths(detail,[90,145,50,173,76,54,61,54,87,73,73,76,76,90,90,95,94,103,99,215,350,110,110,110]);
} else {
heading(detail,7,['Run ID','Genre','EDO','Chord variation','Meter set','BPM','Seed','Bars','Music time','Audio preview',
                 'Listen','MIDI','Groove (1–5)','Harmony (1–5)','Overall (1–5)','Reviewer notes','Meter sequence / bar counts','SB iterations']);
detail.getRange(`B8:S${last}`).values = runs.map(r=>[
  r.run,r.genre,r.edo,r.chart,r.mode,r.bpm,r.seed,r.bars,r.midi_seconds/86400,r.audio_seconds/86400,
  'Play MP3','Open MIDI',null,null,null,null,r.form,r.iterations]);
detail.getRange(`B8:S${last}`).format.rowHeight = 14;
detail.getRange(`J8:K${last}`).setNumberFormat('[m]:ss.0');
detail.getRange(`L8:M${last}`).format.font = {name:font,size:10,color:'#336B87',underline:'single'};
detail.getRange(`N8:Q${last}`).format.fill = '#FFF4D6';
for(const col of ['N','O','P']) detail.dataValidations.add({range:`${col}8:${col}${last}`,rule:{type:'whole',operator:'between',formula1:1,formula2:5}});
widths(detail,[90,145,50,173,76,54,61,54,87,101,82,79,94,103,99,215,350,86]);
}
detail.freezePanes.freezeRows(7);

const chartHeader = shortlist && !expanded ? 12 : 17;
const chartStart = chartHeader+1;
const settingsRow = chartHeader+3+charts.length;
frame(coverage,'Listening suite coverage','G',settingsRow+17);
coverage.getRange('B5').values = [[paired?'Matched pairs':'Total runs']];
coverage.getRange('C5').formulas = [[`=COUNTA('Run configs'!B8:B${last})`]];
coverage.getRange('B6').values = [['Shortest music time']];
coverage.getRange('C6').formulas = [[`=MIN('Run configs'!J8:J${last})`]];
coverage.getRange('C6').setNumberFormat('[m]:ss.0');
const cols = groups.map(([g,e])=>`${g==='Jazz fusion'?'Fusion':'Prog'} ${e}`);
heading(coverage,8,['Meter / form',...cols]);
const count = (field, i, row) => {
  const [g,e] = groups[i];
  return `=COUNTIFS('Run configs'!$C$8:$C$${last},"${g}",'Run configs'!$D$8:$D$${last},${e},'Run configs'!$${field}$8:$${field}$${last},$B${row})`;
};
function coverageBlock(items,start,field) {
  coverage.getRange(`B${start}:B${start+items.length-1}`).values = items.map(x=>[x]);
  coverage.getRange(`C${start}:F${start+items.length-1}`).formulas = items.map((_,j)=>groups.map((_,i)=>count(field,i,start+j)));
  coverage.getRange(`B${start}:F${start+items.length-1}`).format.rowHeight = 14;
}
coverageBlock(modes,9,'F');
heading(coverage,chartHeader,['Chord variation',...cols,'Written chord chart']);
coverageBlock(charts,chartStart,'E');
coverage.getRange(`G${chartStart}:G${chartHeader+charts.length}`).values = charts.map(c=>[runs.find(r=>r.chart===c).chart_text]);
coverage.getRange(`G${chartStart}:G${chartHeader+charts.length}`).format.wrapText = true;
for (const [chart, height] of [['rhythm-changes',64],['jazz-blues',28],['riff-chorus-reprise',28]]) {
  const index = charts.indexOf(chart);
  if (index >= 0) coverage.getRange(`B${chartStart+index}:G${chartStart+index}`).format.rowHeight = height;
}
heading(coverage,settingsRow,['Shared settings','Value','','','']);
const notes = [
  ['Selection',expanded?'One matched pair per chart, with 14 charts and an even split between tunings in each genre.':shortlist?'Two matched pairs, one per genre.':paired?'Each genre has its own 14 charts. Each chart has one matched pair at each EDO.':'Every named chart appears once per genre and EDO. Meters rotate across charts.'],
  ['Meter inventory',shortlist && !expanded?'4/4 fusion and a progressive rock form alternating 7/8, 4/4 and 5/4.':'3/4, 4/4, 5/4, 6/4, 7/4 and 7/8, plus a mixed-meter form.'],
  shortlist ? ['Music time','MIDI duration before the audio render tail.'] : ['Minimum length','Two minutes of MIDI, before the audio render tail.'],
  ['Bridge & GTTM','Prescribed chord/meter graph, sampled bridge, default GTTM weights, temperature 1.'],
  ['Learned prior',paired ? 'Off uses NullPrior. On uses evaluation-all-meters-v1, alpha 1.0, data weight 1.' : 'Off in all takes.'],
  ['MIDI tuning','12-EDO direct MIDI or 19-EDO pitch bends. Pitch bend range ±2 semitones.'],
  ['Fusion programs','Fretless bass, electric piano, clean guitar melody, GM drums.'],
  ['Prog programs','Picked bass, overdriven guitar, organ, square lead, GM drums.'],
  ['Evaluation arranger','Meter-aware evaluation patterns use the project bridge, chord charts, and MIDI renderer.'],
  ['Audio','TiMidity++ stereo preview encoded with LAME MP3 V4.'],
  ['Sources',paired ? 'MusicGeneration jazz charts, fusion drum contour, bridge, and MIDI renderer. Prog charts were written for this suite.' : 'MusicGeneration aimusic/harmony.py, preset meter definitions and the saved MIDI/audio files.'],
  ...(paired ? [
    ['Fusion drums','Native contour in 4/4. Other forms adapt bass-locked kick, rim and snare contrast, ghosts, ride and bell lift, and phrase fills.'],
    ['Drum listening cue','Try JF-12-02. Listen at about 0:19 for the stronger backbeat and 0:38 for the move to ride and bell.'],
    ['Prog harmony','Original power-chord, modal, suspended and chromatic charts. GTTM maps power and sus chords to major-family tokens.'],
    ['Prior training','One denominator-aware count prior trained on the supplied MIDI corpus with all six meters enabled.'],
    ['19-EDO prior','Scoring maps to the nearest trained 12-EDO pitch class. MIDI and playback remain in 19-EDO.'],
    ['MIDI result','Identical means the two MIDI files match byte for byte.'],
  ] : []),
];
coverage.getRange(`B${settingsRow+1}:C${settingsRow+notes.length}`).values=notes;
coverage.getRange(`B${settingsRow+1}:F${settingsRow+notes.length}`).format.rowHeight=14;
widths(coverage,[173,105,105,105,105,465]);
wb.recalculate();
console.log((await wb.inspect({kind:'table',range:'Coverage!B5:F15',include:'values,formulas',tableMaxRows:12,tableMaxCols:5})).ndjson);
console.log((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!',options:{useRegex:true,maxResults:15}})).ndjson);
for(const [name,range] of [['Run configs',shortlist && !expanded?'A1:U9':paired?'A1:P18':'A1:M18'],['Coverage',`A1:G${settingsRow+notes.length}`]]) {
  const png = await wb.render({sheetName:name,range,scale:1,format:'png'});
  await fs.writeFile(`listening-${shortlist ? 'shortlist-' : ''}${name.replace(' ','-')}.png`,new Uint8Array(await png.arrayBuffer()));
}
await (await SpreadsheetFile.exportXlsx(wb)).save(paired?'Listening Evaluation - Prior A-B.xlsx':'Listening Evaluation.xlsx');
