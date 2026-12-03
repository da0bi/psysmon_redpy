# LICENSE
#
# This file is part of psysmon_redpy.
#
'''
REDPy repeating earthquake detection and clustering package for pSysmon.

Provides collection nodes, looper child nodes, and a TraceDisplay visual
optimization plugin for:
- Interactive REDPy STA/LTA, coincidence trigger, and QC tuning in TraceDisplay
- Continuous (TimeWindowLooper: backfill / bothfill) and event-driven
  (EventLooper: catfill) repeating earthquake detection and family clustering
- Post-processing Bokeh timelines, detailed family reports, PDFs, and junk QC
- Catalog curation, small-family pruning, table extension, and catalog matching
'''

name = "REDPy Repeating Earthquakes"
version = "0.2.1"
author = "Daniel Binder"
minPsysmonVersion = "0.0.1"
description = (
    "Automated repeating earthquake detection, cross-correlation clustering, "
    "visual trigger tuning, family waveform stacking, and reporting with REDPy."
)
website = "https://code.usgs.gov/vsc/REDPy"
docEntryPoint = "REDPy_psysmon_guide.md"

collection_node_modules = [
    'redpy_detector',
    'redpy_output',
    'redpy_manage',
    'redpy_family_stack',
]

plugin_modules = [
    'plugins_redpy_trigger',
]

processing_node_modules = []

# Non-intrusive locale safeguard matching psysmon_seismic (prevents locale.Error
# on minimal Linux installations lacking specific UTF-8 locales).
import locale

_orig_setlocale = locale.setlocale


def _safe_setlocale(category, loc=None):
    if loc is None:
        return _orig_setlocale(category)
    try:
        return _orig_setlocale(category, loc)
    except locale.Error:
        for fallback in ('C.utf8', 'en_US.utf8', '', 'C'):
            try:
                return _orig_setlocale(category, fallback)
            except locale.Error:
                continue
        return 'C'


locale.setlocale = _safe_setlocale
