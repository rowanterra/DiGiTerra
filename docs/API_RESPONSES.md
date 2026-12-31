# API response shape

## Success

Routes return the payload at the top level of the JSON body. For example, `/upload` returns `{ "filename": "...", "numcols": 10, ... }`. There is no common wrapper, and each route defines its own fields.

Long-running work (training) reports progress through an `EventSource` stream at `/progress/<id>`. An unknown id returns 404. The server ends a stream after a time limit while the run goes on, and the client connects again. The result stays for two minutes after it was sent.

## Errors

An answer to a request that gives the session a new table (`/upload`, `/join/apply`, `/past-values`, `/column-type`, and `/preprocess` with a rule for values below a detection limit) has the header `X-DiGiTerra-Table`. A page sends the header back with each later request. `/process` and the routes that name columns by position answer `409` with `"table_changed": true` when the session has another table by then. A request without the header has no such check. A new table also clears the column selections of the session, so `/process` answers `400` until `/preprocess` has run on the new table.

The training result, `/predict`, `/import-bundle` and `/loaded-model` name the model of the session (`run_id` in the first two, `run` in the last two). A page sends the name back in the header `X-DiGiTerra-Run`, or as `run=` in the address of a file. `/predict`, `/what-if`, `/run-code`, `/share-info`, `/model-template.csv`, `/export-bundle`, `/download/<file>` and `/user-visualizations/<file>` answer `409` with `"model_changed": true` when the session has another model by then. An answer that names files which a later request can write again has `file_marks`, the time of each file. With that value as `made=` in the address, a file that was written again gets the same `409`. A request without these values has no such check. `HEAD` on the address of a file asks whether the file is available.

HTTP status codes: `400` for a bad request, `404` for a missing resource, `413` for a request body over the upload limit, and `500` for a server error. Every JSON error body has an `error` string:

```json
{ "error": "Human-readable message" }
```

The handlers in `core/errors.py` produce this shape for `ApiError`, `RequestEntityTooLarge`, other HTTP exceptions, and unhandled exceptions. The scripts in `static/js/` show `data.error` when present and a generic "See console for details" message otherwise.

## Main endpoints

| Route | Success | Error |
|-------|---------|-------|
| `POST /upload` | `filename`, `numcols`, `firstcol`, `lastcol`, ... `sheet_name` is present for a workbook, and `sheet_note` when the workbook has more than one sheet. `first_row_note` names a row of units under the header. `number_codes` has the codes such as -999 and their count for each column, with `number_codes_note`. | `{ "error": "..." }` |
| `GET /table-view` | `rows`, and `columns` with one object per column: `index`, `name`, `kind` (`number`, `category`, `true_false`, `date`, `text` or `blank`), `reason` (or null), `first_row` (the first marked row, or null), `limits`, `codes`, `longest`, `read_as_number`, `blanks_made`. | `{ "error": "..." }` |
| `GET /table-view/cells` | `cells` (rows of text) and `marks` (`[row, column]` pairs, counted from the start of the part). The query has `row`, `rows` (at most 200), `column` and `columns` (at most 100). | `{ "error": "..." }` |
| `POST /column-type` | JSON with `column` (a position) and `type` (`number`, or `file` to put the cells of the file back). The answer has `numbers`, `blanks`, `codes` and `unit`, and `detection_limits_note` and `detection_limit_count` of the new table. With `"check": true` the table does not change. | `{ "error": "..." }` |
| `POST /join/check` | `{ "second_file", "first_columns", "second_columns", "suggested", "check" }`. Form fields: `file`, `firstColumns` and `secondColumns` (JSON lists of column names), `ignoreCase`. No table changes. | `{ "error": "..." }` |
| `POST /join/apply` | The fields of `/upload` for the joined table, and `join`, `join_note`, `second_filename`. `table_file` is the name of the CSV file of the joined table, or null with `table_file_note` when no file was written. `past_values_removed` and `past_values_removed_note` are present when the join removed past-value columns. Form fields of `/join/check`, and `keep` (`all` or `matching`) and `repeated` (`stop`, `first` or `all`). | `{ "error": "..." }` |
| `POST /preprocess` | Preprocess result | `{ "error": "..." }` |
| `POST /process` | Model results (SSE progress, then JSON) | `{ "error": "..." }`. 429 when no training slot is free, with `"stopped_run": true` when a stopped run still holds the slot. |
| `GET /run-slot` | `{ "free": bool }`, whether a new run finds a free training slot | none |
| `POST /predict` | Prediction payload | `{ "error": "..." }` |
| `POST /inspect-bundle` | `{ "summary": {...}, "other_allowed": bool }` from the run record of the uploaded model file; `summary.members` is `{listed, problem}` from the comparison of the zip with the hashes in the record, and `summary.origin` is `this`, `this_altered`, or `other` | `{ "error": "..." }` |
| `POST /import-bundle` | `{ "model", "data", "created_at", "package_drift", "origin", "summary", "note" }` | `{ "error": "..." }` |
| `GET /loaded-model` | `{ "has_model": bool, "loaded": bool, "summary": {...} }` | none |
| `GET /share-info` | `{ "model", "file_name", "training_rows_in_model", "training_rows", "reveals", "plots_available", "sender_code" }` | `{ "error": "..." }` |
| `POST /trust-sender` (form: `bundle`, `name`) | `{ "summary", "other_allowed" }`, with `summary.sender.state` equal to `trusted` | `{ "error": "..." }` |
| `GET /trusted-senders` | `{ "senders": [{ "code", "name", "added" }] }` | none |
| `POST /forget-sender` (JSON: `code`) | `{ "removed": true }` | `{ "error": "..." }` |
| `GET /what-if` (optional `?row=N`, a file row of the table of the run) | `{ "available", "token", "model", "problem_type", "targets", "units", "inputs": [{ "name", "kind", "min", "max", "slider_min", "slider_max", "step", "start", "integer" }], "start_from" (`median`, `middle`, or `middle_table_changed`), "table_rows", "row" }`, or `{ "available": false, "reason" }` | `{ "error": "..." }` |
| `POST /what-if` (JSON: `values`, optional `curve`, optional `token` of the `GET` answer) | `{ "outputs": [{ "name", "column", "value", "lower", "upper", "probabilities" }], "outside", "unseen_categories", "outside_target": [{ "name", "min", "max", "rows" }] (regression: targets whose prediction is outside the measured range of the model development file), "novel_row", "capped_columns", "notes", "problem_type", "curve" }`. No file is written. | `{ "error": "..." }`. 400 for a value that is not a finite number and for a `curve` column that the model does not have. 409 with `"model_changed": true` when `token` is of an earlier model. |
| `GET /model-template.csv` | CSV with the feature names as the header row | `{ "error": "..." }` |

The request and response fields are defined in the handlers under `routes/` (`upload.py`, `join.py`, `preprocess.py`, `modeling.py`, `prediction.py`).
