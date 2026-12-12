#!/bin/sh
# Container start: build the index if the documents changed, then serve.
# ingest is quick when the index is current. If it fails the service still
# starts and answers 503 no_documents until an index exists.
set -u

if ! ingest; then
    echo "ingest failed; serving without documents" >&2
fi
exec serve
