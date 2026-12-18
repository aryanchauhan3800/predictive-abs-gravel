"""Create the README figure from the balanced, road-weighted M7.4 scores."""
from pathlib import Path
from html import escape
import csv

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / 'results/m74/means.csv').open() as f:
    values = {r['method']: r for r in csv.DictReader(f) if r['case'] == 'balanced'}
ink, grey, teal = '#102841', '#456078', '#026e63'
svg = ['<svg viewBox="0 0 1120 470" width="1120" height="470" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc">',
       '<title id="title">Stopping distance, wheel slip and longer stops in simulation</title>',
       '<desc id="desc">The 2 m preview has fewer large overruns. M7.4 has a similar mean distance and lower peak slip. The original 5 m policy minimizes peak slip among the five controllers shown.</desc>',
       '<rect width="1120" height="470" rx="18" fill="#f5f8fb"/>',
       '<g font-family="Arial, Helvetica, sans-serif">']

def label(x, y, value, size=18, color=ink, weight=400, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(value)}</text>')

def line(x, y, end, color='#cfdae4', width=2):
    svg.append(f'<path d="M{x} {y} H{end}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

label(34, 36, 'M7.4    /    SIMULATION     •     36 KM/H     •     1,044 ROADS', 15, teal, 700)
label(34, 77, 'How often did preview braking add more than 10 cm?', 30, ink, 700)
label(34, 107, 'Each stop is paired with reactive ABS on the same approach. Lower values are preferable in each column.', 17, grey)
for x, text in ((34,'Controller'),(342,'Mean stop'),(525,'Peak slip'),(691,'Over 10 cm beyond ABS')):
    label(x, 155, text, 17, grey, 700)
line(34, 168, 1085)
for i, (key, name) in enumerate([('ABS','Reactive ABS'),('M63','Original 5 m preview'),('preview_2m','2 m preview'),('risk_off','Adaptive, penalty off'),('M74','Adaptive, penalty on')]):
    y = 198 + 47 * i
    row = values[key]
    col, wt = (teal,700) if key=='M74' else (ink,400)
    if key == 'M74':
        svg.append(f'<rect x="19" y="{y-30}" width="1082" height="46" rx="6" fill="#d9f2ed"/>')
    label(34,y,name,19,col,wt)
    label(342,y,"{:.4f} m".format(float(row['stop_m'])),19,col,wt)
    label(525,y,"{:.2f}%".format(float(row['peak_slip_pct'])),19,col,wt)
    if key=='ABS':
        label(691,y,'Reference',17,grey)
    else:
        v=float(row['over10_pct'])
        line(695,y-6,983,'#d6e1eb',10)
        line(695,y-6,695+24*v,teal if key=='M74' else '#587795',10)
        label(1083,y,f'{v:.2f}%',19,col,wt,'end')
line(34,418,1085)
label(34,448,'Road-weighted means across four material conditions. The 10 cm threshold is specific to this study.',17,grey)
svg.append('</g></svg>')
(ROOT/'docs/figures/overview.svg').write_text('\n'.join(svg)+'\n')
