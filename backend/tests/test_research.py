"""The Research Workspace: the whole journey, isolation between containers and users, and exports."""
import io
import json
import zipfile
from xml.dom import minidom

from conftest import pdf_form

MALWARE = ("Graph neural networks detect malware families from control flow graphs. " * 20,
           "The evaluation uses a single dataset and reports accuracy only. " * 20)
IMAGING = ("Convolutional models segment tumours in magnetic resonance images. " * 20,)


def make_container(client, person, name="Malware"):
    reply = client.post("/api/research/containers", headers=person.headers,
                        json={"name": name, "subject": "Security", "description": "Detect malware"})
    assert reply.status_code == 201, reply.json
    return reply.json["id"]


def upload(client, person, container, *pages, name="paper.pdf"):
    return client.post(f"/api/research/containers/{container}/papers", headers=person.headers,
                       data=pdf_form(*pages, name=name))


def generate(client, person, container, kind, ids, options=None):
    reply = client.post(f"/api/research/containers/{container}/reports", headers=person.headers,
                        json={"kind": kind, "paper_ids": ids, "options": options or {}})
    assert reply.status_code == 201, reply.json
    report = reply.json
    for _ in range(40):
        if report["status"] == "ready":
            return report
        reply = client.post(f"/api/research/reports/{report['id']}/step", headers=person.headers)
        assert reply.status_code == 200, reply.json
        report = reply.json
    raise AssertionError("the report never finished")


def whole_text(report):
    return json.dumps(report["content"])


def test_containers_need_their_required_fields(client, alice):
    reply = client.post("/api/research/containers", headers=alice.headers, json={"name": "x"})
    assert reply.status_code == 400
    assert client.get("/api/research/containers").status_code == 401


def test_the_six_features_from_upload_to_export(client, alice):
    container = make_container(client, alice)
    first = upload(client, alice, container, *MALWARE, name="gnn.pdf").json
    second = upload(client, alice, container, *IMAGING, name="mri.pdf").json
    assert first["page_count"] == 2 and first["status"] == "ready"
    assert upload(client, alice, container, *MALWARE, name="again.pdf").status_code == 409
    ids = [first["id"], second["id"]]

    analysis = generate(client, alice, container, "analysis", ids)
    titles = [s["title"] for s in analysis["content"]["sections"]]
    assert "Research methodology" in titles and "Limitations" in titles and "Overview" in titles
    assert analysis["sources"][0]["authors"] == "A. Author, B. Writer" and analysis["sources"][0]["year"] == 2024
    text = whole_text(analysis)
    assert "[P1 p.1]" in text and "[P2 p.1]" in text
    # Citations of pages or papers the model was not given are dropped.
    assert "p.999" not in text and "P9" not in text

    matrix = generate(client, alice, container, "matrix", ids)
    table = matrix["content"]["sections"][0]["table"]
    assert len(table["rows"]) == 2 and "Research gap" in table["columns"]
    added = client.post(f"/api/research/reports/{matrix['id']}/columns", headers=alice.headers,
                        json={"name": "Hardware"}).json
    table = added["content"]["sections"][0]["table"]
    assert table["columns"][-1] == "Hardware" and table["rows"][1][-1] == "Cell for paper 2 [P2 p.1]"

    comparison = generate(client, alice, container, "comparison", ids)
    assert comparison["content"]["sections"][0]["table"]["columns"] == ["Aspect", "P1", "P2"]
    assert "P9" not in whole_text(comparison)

    gaps = generate(client, alice, container, "gaps", ids)
    badges = {s["title"]: s.get("badge") for s in gaps["content"]["sections"]}
    assert badges["Grounded gap"] == "Evidence-supported"
    assert badges["Unfounded gap"] == "Speculative suggestion"

    topics = generate(client, alice, container, "topics", ids, {"difficulty": "Beginner", "bad": "x"})
    assert topics["options"] == {"difficulty": "Beginner"}
    saved = client.post(f"/api/research/reports/{topics['id']}/topics/topic2", headers=alice.headers)
    assert saved.status_code == 201

    method = generate(client, alice, container, "methodology", ids)
    assert len(method["content"]["sections"]) == 17 and method["content"]["workflow"] == ["Collect", "Train", "Test"]
    rewritten = client.post(f"/api/research/reports/{method['id']}/sections/ethics", headers=alice.headers,
                            json={"instruction": "shorter"}).json
    assert "A rewritten section [P1 p.1]." in whole_text(rewritten)

    # Editing, renaming and persistence.
    content = method["content"]
    content["sections"][0]["markdown"] = "My own words."
    content["sections"][0]["badge"] = "Evidence-supported"
    edited = client.put(f"/api/research/reports/{method['id']}", headers=alice.headers,
                        json={"title": "My plan", "content": content})
    assert edited.status_code == 200
    again = client.get(f"/api/research/reports/{method['id']}", headers=alice.headers).json
    assert again["title"] == "My plan" and again["content"]["sections"][0]["markdown"] == "My own words."
    assert "badge" not in again["content"]["sections"][0]

    # Regenerating keeps the old report.
    copy = client.post(f"/api/research/reports/{method['id']}/regenerate", headers=alice.headers).json
    assert copy["id"] != method["id"]
    page = client.get(f"/api/research/containers/{container}", headers=alice.headers).json
    assert len(page["reports"]) == 7 and len(page["papers"]) == 2 and page["saved_topics"][0]["title"] == "Topic 2"

    for kind in ("docx", "xlsx", "csv"):
        reply = client.get(f"/api/research/reports/{matrix['id']}/export/{kind}", headers=alice.headers)
        assert reply.status_code == 200 and reply.data
        if kind != "csv":
            archive = zipfile.ZipFile(io.BytesIO(reply.data))
            for name in archive.namelist():
                minidom.parseString(archive.read(name))
        else:
            assert "Research gap" in reply.data.decode("utf-8-sig")
    reply = client.get(f"/api/research/reports/{analysis['id']}/export/docx", headers=alice.headers)
    assert reply.status_code == 200
    assert client.get(f"/api/research/reports/{analysis['id']}/export/csv",
                      headers=alice.headers).status_code == 400


def test_containers_and_users_cannot_see_each_others_papers(client, alice, bob):
    malware = make_container(client, alice, "Malware")
    imaging = make_container(client, alice, "Imaging")
    paper = upload(client, alice, malware, *MALWARE).json
    upload(client, alice, imaging, *IMAGING)

    # Another container cannot use the paper, even for the same person.
    reply = client.post(f"/api/research/containers/{imaging}/reports", headers=alice.headers,
                        json={"kind": "matrix", "paper_ids": [paper["id"]]})
    assert reply.status_code == 404
    papers = client.get(f"/api/research/containers/{imaging}", headers=alice.headers).json["papers"]
    assert [p["id"] for p in papers] != [paper["id"]] and len(papers) == 1

    report = generate(client, alice, malware, "matrix", [paper["id"]])
    for method, path in (("get", f"/containers/{malware}"), ("delete", f"/containers/{malware}"),
                         ("get", f"/papers/{paper['id']}/link"), ("delete", f"/papers/{paper['id']}"),
                         ("get", f"/reports/{report['id']}"), ("post", f"/reports/{report['id']}/step"),
                         ("delete", f"/reports/{report['id']}"),
                         ("get", f"/reports/{report['id']}/export/docx"),
                         ("post", f"/reports/{report['id']}/regenerate")):
        reply = getattr(client, method)(f"/api/research{path}", headers=bob.headers)
        assert reply.status_code == 404, path
    assert upload(client, bob, malware, *IMAGING).status_code == 404
    assert client.get("/api/research/containers", headers=bob.headers).json == []
    for table in ("research_containers", "research_papers", "research_pages", "research_reports"):
        try:
            rows = bob.db.table(table).select("*").execute().data
        except Exception:
            rows = []
        assert rows == [], table


def test_bad_uploads_are_refused_with_a_reason(client, alice):
    container = make_container(client, alice)
    url = f"/api/research/containers/{container}/papers"
    for data, name, words in ((b"hello", "a.pdf", "not look like"), (b"%PDF-1.4 broken", "b.pdf", "could not be read"),
                              (b"text", "c.txt", "Only PDF")):
        reply = client.post(url, headers=alice.headers, data=pdf_form(name=name, data=data))
        assert reply.status_code == 400 and words in reply.json["error"]
    reply = client.post(url, headers=alice.headers, data=pdf_form(data=b"%PDF" + b"0" * (11 * 1024 * 1024)))
    assert reply.status_code == 413
    assert upload(client, alice, container, "", name="scan.pdf").status_code == 400


def test_removing_papers_and_containers(client, alice):
    container = make_container(client, alice)
    paper = upload(client, alice, container, *MALWARE).json
    report = generate(client, alice, container, "matrix", [paper["id"]])
    link = client.get(f"/api/research/papers/{paper['id']}/link", headers=alice.headers).json["url"]
    assert "token=" in link

    assert client.delete(f"/api/research/papers/{paper['id']}", headers=alice.headers).status_code == 200
    # The finished report stays readable; it cannot be generated again without the paper.
    assert client.get(f"/api/research/reports/{report['id']}", headers=alice.headers).status_code == 200
    reply = client.post(f"/api/research/reports/{report['id']}/regenerate", headers=alice.headers)
    assert reply.status_code == 404

    assert client.delete(f"/api/research/containers/{container}", headers=alice.headers).status_code == 200
    assert client.get(f"/api/research/reports/{report['id']}", headers=alice.headers).status_code == 404
    assert client.get("/api/research/containers", headers=alice.headers).json == []


def test_a_busy_ai_tells_the_browser_how_long_to_wait(client, alice, monkeypatch):
    from recallo.services.ai import Busy

    container = make_container(client, alice)
    paper = upload(client, alice, container, *IMAGING).json
    report = client.post(f"/api/research/containers/{container}/reports", headers=alice.headers,
                         json={"kind": "analysis", "paper_ids": [paper["id"]]}).json

    def busy(*args, **kwargs):
        raise Busy(42)

    monkeypatch.setattr("recallo.services.ai.ChatModel.ask_json", busy)
    reply = client.post(f"/api/research/reports/{report['id']}/step", headers=alice.headers)
    assert reply.status_code == 503 and reply.json["retry_after"] == 43
    monkeypatch.undo()
    reply = client.post(f"/api/research/reports/{report['id']}/step", headers=alice.headers)
    assert reply.status_code == 200 and reply.json["progress"]["done"] == 1
