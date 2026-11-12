from django.conf import settings
from django.db import models

class Profile(models.Model):
    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="portal_profile")
    organization = models.CharField(max_length=180, blank=True)
    bot_name = models.CharField(max_length=100, default="DocBot")
    specialty = models.CharField(max_length=300, blank=True)
    answer_style = models.CharField(max_length=300, default="Odpowiadaj po polsku, zwięźle i podawaj źródła.")
    onboarded = models.BooleanField(default=False)

    @property
    def answer_system_prompt(self):
        return (f"Jesteś {self.bot_name}, specjalistą w zakresie: {self.specialty or 'wgranych dokumentów'}. "
                f"{self.answer_style} Odpowiadaj na podstawie źródeł i nie wymyślaj brakujących informacji.")

class KnowledgeDocument(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="knowledge_documents")
    doc_id = models.CharField(max_length=100, unique=True)
    title = models.CharField(max_length=255)
    created_at = models.DateTimeField(auto_now_add=True)

class Chat(models.Model):
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name="chats")
    title = models.CharField(max_length=180, default="Nowa rozmowa")
    doc_id = models.CharField(max_length=100, blank=True)
    document_title = models.CharField(max_length=255, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

class Message(models.Model):
    chat = models.ForeignKey(Chat, on_delete=models.CASCADE, related_name="messages")
    role = models.CharField(max_length=16, choices=(("user", "Użytkownik"), ("assistant", "Asystent")))
    content = models.TextField()
    extra = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
