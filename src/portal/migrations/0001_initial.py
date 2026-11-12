from django.conf import settings
from django.db import migrations, models
import django.db.models.deletion

class Migration(migrations.Migration):
    initial = True
    dependencies = [migrations.swappable_dependency(settings.AUTH_USER_MODEL)]
    operations = [
        migrations.CreateModel(name="Profile", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
            ("organization", models.CharField(blank=True, max_length=180)), ("bot_name", models.CharField(default="DocBot", max_length=100)),
            ("specialty", models.CharField(blank=True, max_length=300)), ("answer_style", models.CharField(default="Odpowiadaj po polsku, zwięźle i podawaj źródła.", max_length=300)),
            ("onboarded", models.BooleanField(default=False)),
            ("user", models.OneToOneField(on_delete=django.db.models.deletion.CASCADE, related_name="portal_profile", to=settings.AUTH_USER_MODEL)),
        ]),
        migrations.CreateModel(name="KnowledgeDocument", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
            ("doc_id", models.CharField(max_length=100, unique=True)), ("title", models.CharField(max_length=255)),
            ("created_at", models.DateTimeField(auto_now_add=True)),
            ("user", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="knowledge_documents", to=settings.AUTH_USER_MODEL)),
        ]),
        migrations.CreateModel(name="Chat", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
            ("title", models.CharField(default="Nowa rozmowa", max_length=180)), ("doc_id", models.CharField(blank=True, max_length=100)),
            ("document_title", models.CharField(blank=True, max_length=255)), ("created_at", models.DateTimeField(auto_now_add=True)),
            ("updated_at", models.DateTimeField(auto_now=True)),
            ("user", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="chats", to=settings.AUTH_USER_MODEL)),
        ]),
        migrations.CreateModel(name="Message", fields=[
            ("id", models.BigAutoField(auto_created=True, primary_key=True, serialize=False, verbose_name="ID")),
            ("role", models.CharField(choices=[("user", "Użytkownik"), ("assistant", "Asystent")], max_length=16)),
            ("content", models.TextField()), ("extra", models.JSONField(blank=True, default=dict)), ("created_at", models.DateTimeField(auto_now_add=True)),
            ("chat", models.ForeignKey(on_delete=django.db.models.deletion.CASCADE, related_name="messages", to="portal.chat")),
        ]),
    ]
