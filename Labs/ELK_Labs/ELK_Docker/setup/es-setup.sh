#!/bin/sh
# Loads the index templates before Logstash writes anything, so every field gets the right type
set -e
for template in /templates/*.json; do
  name=$(basename "$template" .json)
  curl -sf -X PUT "http://elasticsearch:9200/_index_template/$name" \
    -H 'Content-Type: application/json' --data-binary "@$template" > /dev/null
  echo "Index template '$name' loaded"
done
