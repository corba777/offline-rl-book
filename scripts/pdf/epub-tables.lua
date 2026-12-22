-- EPUB only (scripts/build_pdf.py). Pandoc gives wide pipe tables relative column
-- widths and writes them as <col style="width: 33%">. MuPDF and readers built on it
-- resolve those percentages against a tiny width and draw the table as a thin column
-- of broken words. Without the widths every reader sizes the columns from the content.
function Table(t)
  for i, spec in ipairs(t.colspecs) do
    t.colspecs[i] = {spec[1], pandoc.ColWidthDefault}
  end
  return t
end
