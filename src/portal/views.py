import hashlib
import json
import re
from pathlib import Path

import requests
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.models import User
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views.decorators.http import require_POST

from .models import Chat, KnowledgeDocument, Message, Profile

_LOCAL_ORCHESTRATOR = None


def _get_local_orchestrator():
    global _LOCAL_ORCHESTRATOR
    if _LOCAL_ORCHESTRATOR is None:
        from app.agent.orchestrator import AgentOrchestrator

        _LOCAL_ORCHESTRATOR = AgentOrchestrator()
    return _LOCAL_ORCHESTRATOR


def _mock_ingest_document(filename: str, data: bytes) -> dict:
    """Mock indeksowania dokumentu na potrzeby działania samego frontendu (przed napisaniem backendu)."""
    uploads_dir = Path(settings.BASE_DIR) / "data" / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    (uploads_dir / safe_name).write_bytes(data or b"")

    stem = re.sub(r"[^a-z0-9]+", "_", Path(safe_name).stem.lower()).strip("_") or "dokument"
    digest = hashlib.sha1((safe_name + str(len(data or b""))).encode("utf-8")).hexdigest()[:8]
    doc_id = f"{stem}_{digest}"
    return {
        "doc_id": doc_id,
        "title": Path(safe_name).stem,
        "filename": safe_name,
        "chunks_indexed": 24,
        "mock": True,
    }


def _mock_ask_response(question: str, doc_id: str | None, document_title: str | None) -> dict:
    """Mock odpowiedzi RAG zwracany przez frontend, dopóki pliki backendu w `app/` są puste."""
    doc_label = document_title or doc_id or "Wybrany dokument"
    answer = (
        f"**[Tryb Mock Frontend]** Przykładowa odpowiedź wygenerowana dla pytania: *„{question}”*.\n\n"
        f"- **Analizowany dokument**: `{doc_label}`\n"
        "- **Status backendu (`src/app/`)**: szkielety plików przygotowane do implementacji (ekstrakcja PDF/MD/CSV, chunking IDI, ChromaDB + SQLite oraz orchestrator agentowy).\n"
        "- Po uzupełnieniu modułów w `src/app/` widok automatycznie przełączy się z odpowiedzi mock na rzeczywisty silnik RAG.\n\n"
        "**Źródła:**\n"
        f"- {doc_label} — Sekcja demonstracyjna (str. 1)"
    )
    citations = [
        {
            "chunk_id": f"{doc_id or 'mock'}_c001",
            "doc_id": doc_id or "mock_doc",
            "doc_title": doc_label,
            "breadcrumb": f"{doc_label} > Sekcja demonstracyjna",
            "page": 1,
            "density_score": 0.45,
            "strategy": "mock_preview",
            "score": 0.98,
            "images": [],
            "snippet": f"Przykładowy fragment źródłowy powiązany z pytaniem: {question[:120]}",
        }
    ]
    return {
        "answer": answer,
        "reply": answer,
        "images": [],
        "citations": citations,
        "mock": True,
    }


def _backend_error(response: requests.Response) -> str:
    try:
        return str(response.json().get("detail") or response.text[:300])
    except Exception:
        return response.text[:300] or f"HTTP {response.status_code}"


def _ingest_via_backend(filename: str, data: bytes, content_type: str) -> dict:
    """Wysyła plik do serwera FastAPI (/ingest). Gdy serwer nie działa (brak połączenia), uruchamia pipeline w procesie.
    Błędy backendu są zgłaszane użytkownikowi — bez cichego przełączania na atrapę."""
    try:
        response = requests.post(
            f"{settings.DOCBOT_API_URL}/ingest",
            files={"file": (filename, data, content_type or "application/octet-stream")},
            timeout=settings.DOCBOT_INGEST_TIMEOUT_S,
        )
    except requests.ConnectionError:
        from app.ingestion import pipeline

        return pipeline.ingest_bytes(filename=filename, data=data, content_type=content_type)
    if response.status_code >= 400:
        raise RuntimeError(_backend_error(response))
    return response.json()["document"]


def _ask_via_backend(
    question: str,
    session_id: str,
    doc_id: str | None,
    system_prompt: str | None,
    document_title: str | None = None,
) -> dict:
    """Wysyła pytanie do FastAPI (/ask); gdy serwer nie działa, używa AgentOrchestrator w procesie.
    Błędy backendu są zgłaszane (widok zwróci komunikat), bez zwracania atrapy odpowiedzi."""
    payload = {
        "question": question,
        "session_id": session_id,
        "doc_id": doc_id or None,
        "system_prompt": system_prompt,
    }
    try:
        r = requests.post(f"{settings.DOCBOT_API_URL}/ask", json=payload, timeout=settings.DOCBOT_ASK_TIMEOUT_S)
    except requests.ConnectionError:
        return _get_local_orchestrator().ask(
            question=question,
            session_id=session_id,
            doc_id=doc_id or None,
            system_prompt=system_prompt,
        )
    if r.status_code >= 400:
        raise RuntimeError(_backend_error(r))
    return r.json()


def _flash_warnings(request, docs: list[dict]) -> None:
    """Ostrzeżenia parsera (np. „wykryto osobne tabele”, „kolumna zostaje tekstem”) widzi użytkownik na stronie czatu:
    przy tabelach wie wtedy, czy może ufać sumom."""
    for d in docs:
        for w in d.get("warnings") or []:
            messages.warning(request, f"{d.get('title') or d.get('filename') or 'Dokument'}: {w}")


def _profile(user):
    return Profile.objects.get_or_create(user=user)[0]


def register(request):
    if request.user.is_authenticated:
        return redirect("home")
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        email = request.POST.get("email", "").strip()
        password = request.POST.get("password", "")
        name = request.POST.get("name", "").strip()
        organization = request.POST.get("organization", "").strip()
        if not all((username, email, password, name, organization)):
            messages.error(request, "Uzupełnij wszystkie pola.")
        elif User.objects.filter(username=username).exists() or User.objects.filter(email=email).exists():
            messages.error(request, "Ten login lub adres e-mail jest już używany.")
        else:
            first, *last = name.split(" ", 1)
            user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
                first_name=first,
                last_name=last[0] if last else "",
            )
            Profile.objects.create(user=user, organization=organization)
            login(request, user)
            return redirect("onboarding")
    return render(request, "portal/auth.html", {"mode": "register"})


def login_view(request):
    if request.user.is_authenticated:
        return redirect("home")
    if request.method == "POST":
        user = authenticate(
            request,
            username=request.POST.get("username", ""),
            password=request.POST.get("password", ""),
        )
        if user:
            login(request, user)
            return redirect("home")
        messages.error(request, "Nieprawidłowy login lub hasło.")
    return render(request, "portal/auth.html", {"mode": "login"})


def logout_view(request):
    logout(request)
    return redirect("login")


@login_required
def home(request):
    profile = _profile(request.user)
    if not profile.onboarded:
        return redirect("onboarding")
    chats = request.user.chats.all().order_by("-updated_at")
    chat = chats.first()
    if not chat:
        chat = Chat.objects.create(user=request.user)
        return redirect("chat", chat_id=chat.id)
    return redirect("chat", chat_id=chat.id)


@login_required
def onboarding(request):
    p = _profile(request.user)
    if request.method == "POST":
        p.bot_name = request.POST.get("bot_name", "DocBot").strip() or "DocBot"
        p.specialty = request.POST.get("specialty", "").strip()
        p.answer_style = request.POST.get("answer_style", "").strip() or p.answer_style
        files = request.FILES.getlist("files")
        if not files:
            messages.error(request, "Dodaj co najmniej jeden dokument, aby utworzyć bazę wiedzy.")
            return render(request, "portal/onboarding.html", {"profile": p})
        indexed = []
        try:
            for f in files:
                indexed.append(_ingest_via_backend(f.name, f.read(), f.content_type))
        except Exception as exc:
            messages.error(request, f"Nie udało się zaindeksować plików: {exc}")
            return render(request, "portal/onboarding.html", {"profile": p})
        p.onboarded = True
        p.save()
        _flash_warnings(request, indexed)
        for d in indexed:
            doc_id = d.get("doc_id", "")
            title = d.get("title") or d.get("filename", "")
            if doc_id:
                KnowledgeDocument.objects.update_or_create(
                    doc_id=doc_id, defaults={"user": request.user, "title": title}
                )
                Chat.objects.create(
                    user=request.user,
                    doc_id=doc_id,
                    document_title=title,
                    title=title or "Rozmowa",
                )
        return redirect("home")
    return render(request, "portal/onboarding.html", {"profile": p})


@login_required
def chat(request, chat_id):
    c = get_object_or_404(Chat, user=request.user, id=chat_id)
    return render(
        request,
        "portal/chat.html",
        {
            "chat": c,
            "chats": request.user.chats.all().order_by("-updated_at"),
            "chat_messages": c.messages.all(),  # nie „messages”: ta nazwa należy do komunikatów flash z base.html
        },
    )


@login_required
def new_chat(request):
    if request.method == "POST":
        files = request.FILES.getlist("files")
        if not files:
            messages.error(request, "Wybierz co najmniej jeden dokument.")
            return render(request, "portal/new_chat.html")
        created, ingested = [], []
        try:
            for f in files:
                doc = _ingest_via_backend(f.name, f.read(), f.content_type)
                ingested.append(doc)
                doc_id = doc.get("doc_id", "")
                title = doc.get("title") or doc.get("filename") or f.name
                if not doc_id:
                    raise ValueError(f"API nie zwróciło identyfikatora dla pliku {f.name}.")
                KnowledgeDocument.objects.update_or_create(
                    doc_id=doc_id, defaults={"user": request.user, "title": title}
                )
                created.append(
                    Chat.objects.create(
                        user=request.user,
                        doc_id=doc_id,
                        document_title=title,
                        title=title,
                    )
                )
        except Exception as exc:
            messages.error(request, f"Nie udało się dodać dokumentu: {exc}")
            return render(request, "portal/new_chat.html")
        _flash_warnings(request, ingested)
        return redirect("chat", chat_id=created[0].id)
    return render(request, "portal/new_chat.html")


@login_required
@require_POST
def ask(request, chat_id):
    c = get_object_or_404(Chat, user=request.user, id=chat_id)
    if c.doc_id and not KnowledgeDocument.objects.filter(user=request.user, doc_id=c.doc_id).exists():
        return JsonResponse({"error": "Ten dokument nie jest dostępny na Twoim koncie."}, status=403)
    try:
        question = json.loads(request.body).get("question", "").strip()
    except Exception:
        question = ""
    if not question:
        return JsonResponse({"error": "Wpisz pytanie."}, status=400)
    Message.objects.create(chat=c, role="user", content=question)
    p = _profile(request.user)
    try:
        result = _ask_via_backend(
            question=question,
            session_id=f"django-{request.user.id}-{c.id}",
            doc_id=c.doc_id or None,
            system_prompt=p.answer_system_prompt,
            document_title=c.document_title or c.title,
        )
        answer = result.get("answer") or result.get("reply") or "Nie udało się uzyskać odpowiedzi."
        Message.objects.create(
            chat=c,
            role="assistant",
            content=answer,
            extra={"images": result.get("images", []), "citations": result.get("citations", [])},
        )
        if c.title == "Nowa rozmowa":
            c.title = question[:70]
        c.save()
        return JsonResponse(
            {
                "answer": answer,
                "reply": answer,
                "images": result.get("images", []),
                "citations": result.get("citations", []),
            }
        )
    except Exception as exc:
        return JsonResponse({"error": f"Agent jest chwilowo niedostępny: {exc}"}, status=502)


@login_required
def profile(request):
    p = _profile(request.user)
    if request.method == "POST":
        request.user.first_name = request.POST.get("first_name", "").strip()
        request.user.last_name = request.POST.get("last_name", "").strip()
        request.user.email = request.POST.get("email", "").strip()
        request.user.save()
        p.organization = request.POST.get("organization", "").strip()
        p.bot_name = request.POST.get("bot_name", "DocBot").strip()
        p.specialty = request.POST.get("specialty", "").strip()
        p.answer_style = request.POST.get("answer_style", "").strip()
        p.save()
        messages.success(request, "Zapisano profil.")
    return render(request, "portal/profile.html", {"profile": p})
