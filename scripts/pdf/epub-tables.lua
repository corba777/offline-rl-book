-- EPUB only (scripts/build_pdf.py). Pandoc gives wide pipe tables relative column
-- widths and writes them as <col style="width: 33%">. MuPDF and readers built on it
-- resolve those percentages against a tiny width and draw the table as a thin column
-- of broken words. Without the widths every reader sizes the columns from the content.
-- Tables that fit on a page also go into a <div>, which epub.css keeps in one piece:
-- "whole" for the small ones, "keep" for the rest. A long one may break, or it would
-- leave most of a page empty.
local KEEP_ROWS, WHOLE_CHARS, KEEP_CHARS = 12, 500, 1500

function Table(t)
  for i, spec in ipairs(t.colspecs) do
    t.colspecs[i] = {spec[1], pandoc.ColWidthDefault}
  end
  local rows = #t.head.rows
  for _, body in ipairs(t.bodies) do rows = rows + #body.body end
  local chars = utf8.len(pandoc.utils.stringify(t))
  if rows <= KEEP_ROWS and chars <= KEEP_CHARS then
    return pandoc.Div({t}, pandoc.Attr("", {chars <= WHOLE_CHARS and "whole" or "keep"}))
  end
  return t
end
