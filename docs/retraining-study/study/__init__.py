"""Code that more than one script of the study uses. A calculation that only one script needs stays in that script.

    folders, periods, resample, metrics, recheck      know nothing about the project code
    project                                           the only door to the project code at commit cb70ab8
    labels, training, approval                        shared steps on top of the modules above
    timing/, trust/, repeat/                          one folder per topic; they do not import each other

The verify_*.py scripts calculate the results a second time. They may import folders and recheck only, so that a
mistake in the modules above cannot hide itself. tests/test_study_layers.py checks both rules.
"""
