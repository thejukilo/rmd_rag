"""Data collectors: pull raw sources into the data/raw/ ingestion contract.

Given no API access to any system, every collector works from what a
non-admin can produce: an HTML crawl, a Salesforce report export, or a Google
Takeout archive. Each writes normalized files that supportrag.ingest can read.
"""
