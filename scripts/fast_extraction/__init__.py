"""Fast extraction of report and earnings-call language for preliminary results.

Text is never rewritten by a model: report text comes from the PDF's own text
layer (PyMuPDF blocks), call text from the speaker turns of the call data, and
GPT returns labels keyed to block ids only. A separate comparison sends a few
reports to GPT for a full transcription, to measure how that route compares.

Modules: ``schemas`` (every record), ``blocks`` (text blocks from PDFs and
calls), ``labels`` (GPT labelling by block id and passages), ``transcribe``
(GPT transcription of PDF pages), ``compare`` (word-level comparison of two
texts), ``store`` (content-addressed storage and record files).
"""
