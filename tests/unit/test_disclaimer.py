"""The disclaimer of the authors is on the first page and on the Documentation page."""

from app import app


def test_the_first_page_and_the_documentation_have_the_same_disclaimer():
    html = app.test_client().get("/").get_data(as_text=True)
    first_page, documentation = html.split('<div id="documentation"', 1)
    for part in (first_page, documentation):
        text = " ".join(part.split())
        assert text.count("We have done our best to keep errors in DiGiTerra to a minimum") == 1
        assert '<a href="https://github.com/rowanterra/DiGiTerra/issues" target="_blank" rel=' in text
        assert "verified with a collaborator who understands the data or statistics and can verify" in text
        assert "provided as is under the MIT License, and the authors are not liable" in text
    assert "This project was funded by the Department of Energy" in first_page
    assert "not intended for production use" not in html
