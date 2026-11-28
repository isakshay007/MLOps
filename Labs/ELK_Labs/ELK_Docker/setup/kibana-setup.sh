#!/bin/sh
# Imports the data views, visualizations, saved searches and dashboard into Kibana
set -e
curl -sf -X POST "http://kibana:5601/api/saved_objects/_import?overwrite=true" \
  -H 'kbn-xsrf: true' --form file=@/kibana/dashboard.ndjson -o /tmp/import.json
cat /tmp/import.json
echo
grep -q '"success":true' /tmp/import.json
# Show dates in UTC: the events are dated 1 July of each year, which reads oddly in other timezones
curl -sf -X POST "http://kibana:5601/internal/kibana/settings" -H 'kbn-xsrf: true' \
  -H 'x-elastic-internal-origin: Kibana' \
  -H 'Content-Type: application/json' -d '{"changes":{"dateFormat:tz":"UTC"}}' > /dev/null
echo "Dashboard ready: http://localhost:5601/app/dashboards#/view/air-quality-ml-monitoring"
