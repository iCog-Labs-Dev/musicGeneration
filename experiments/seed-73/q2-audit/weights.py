from aimusic.app import cli
from unittest.mock import patch
import sys
class Captured(Exception): pass
def record(*args,**kwargs):
 w=kwargs["prior_weights"]
 print('Received by prog composer',w.lambda_section_style,w.lambda_target_tension,w.lambda_groove_energy)
 raise Captured
for mode in ('a','b'):
 sys.argv=['aimusic','generate','--method',mode,'--arrangement','progressive-rock','--no-rough-mix','--lambda-section-style','0.7','--lambda-target-tension','0.4','--lambda-groove-energy','0.3']
 with patch.object(cli,'compose_progressive_rock',record), patch.object(cli,'_genre_settings',return_value=None):
  print('Method',mode,'requested',0.7,0.4,0.3)
  try: cli.main()
  except Captured:pass
