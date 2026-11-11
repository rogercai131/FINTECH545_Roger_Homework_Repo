-- Pandoc Lua filter used only when building Assignment3_Answers.pdf.
-- Sets a smaller font for tables in the LaTeX output so the wide result tables fit the page:
-- tables with 8 or more columns get \scriptsize, all others \footnotesize. Answers.md itself stays plain markdown.
function Table(tbl)
  if not FORMAT:match("latex") then
    return nil
  end
  local size = (#tbl.colspecs >= 8) and "\\scriptsize" or "\\footnotesize"
  return {
    pandoc.RawBlock("latex", "{" .. size),
    tbl,
    pandoc.RawBlock("latex", "}"),
  }
end
