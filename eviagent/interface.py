"""Prediction landmarks and the four observed input streams."""

LANDMARKS = ('preop', 'operative', 'postpath')
PHASES = {
    'preop': ('preoperative',),
    'operative': ('preoperative', 'operative_day'),
    'postpath': ('preoperative', 'operative_day', 'postoperative'),
}
STAGE_INDEX = {'preop': 0, 'operative': 2, 'postpath': 1}
WSI_STAGES = ('postpath',)
PHASE = {'unknown': 0, 'preoperative': 1, 'operative_day': 2, 'postoperative': 3}
MODALITIES = ('ct', 'wsi', 'text', 'tab')
PAIRS = (('ct', 'text'), ('wsi', 'text'), ('ct', 'wsi'), ('text', 'tab'))
