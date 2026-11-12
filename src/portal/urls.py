from django.urls import path
from . import views

urlpatterns = [
    path("", views.home, name="home"), path("register/", views.register, name="register"),
    path("login/", views.login_view, name="login"), path("logout/", views.logout_view, name="logout"),
    path("onboarding/", views.onboarding, name="onboarding"), path("chat/<int:chat_id>/", views.chat, name="chat"),
    path("chat/new/", views.new_chat, name="new_chat"), path("api/chat/<int:chat_id>/ask/", views.ask, name="ask"),
    path("profile/", views.profile, name="profile"),
]
