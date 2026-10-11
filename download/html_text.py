from html.parser import HTMLParser


# https://docs.python.org/3/library/html.parser.html
class NewsParser(HTMLParser):
    TAGS = {"p", "li", "h1", "h2", "h3", "h4", "blockquote", "tr", "br", "div", "section", "figure", "figcaption", "h5", "h6", "ul", "ol", "table"}
    SKIP_TAGS = {"script", "style", "noscript", "svg"}

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self.skipping = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.SKIP_TAGS:
            self.skipping += 1
        elif tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.SKIP_TAGS:
            self.skipping = max(0, self.skipping - 1)
        elif tag in self.TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skipping:
            self.parts.append(data)


def get_text(html: str):
    np = NewsParser()
    np.feed(html)
    lines = (" ".join(l.split()) for l in "".join(np.parts).splitlines())
    return "\n".join(l for l in lines if l)