import os
from pymongo import MongoClient
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configuration de la base de données
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
DB_NAME = "data_analysis_db"
client = MongoClient(MONGO_URI)
db = client[DB_NAME]

# Collections
agents_collection = db.agents
messages_collection = db.messages


def initialize_database():
    """Initialise la base de données avec les données par défaut si elle est vide."""

    # Suppression des collections existantes pour un nouveau départ
    agents_collection.drop()
    messages_collection.drop()
    logger.info("Collections 'agents' et 'messages' supprimées pour réinitialisation.")

    # 1. Initialisation des agents
    agents_data = [
        {"id": "chef-projet", "name": "Chef de Projet IA", "description": "Orchestre l'ensemble des tâches d'analyse.",
         "color": "bg-ai-blue-500", "textColor": "text-ai-blue-700", "bgColor": "bg-ai-blue-50"},
        {"id": "ingenieur-donnees", "name": "Ingénieur Données", "description": "Prétraite et nettoie les données.",
         "color": "bg-green-500", "textColor": "text-green-700", "bgColor": "bg-green-50"},
        {"id": "analyste-exploratoire", "name": "Analyste Exploratoire",
         "description": "Génère des visualisations et des statistiques descriptives.", "color": "bg-orange-500",
         "textColor": "text-orange-700", "bgColor": "bg-orange-50"},
        {"id": "modelisateur-ml", "name": "Modélisateur ML",
         "description": "Entraîne, évalue et sauvegarde les modèles de machine learning.", "color": "bg-ai-purple-500",
         "textColor": "text-ai-purple-700", "bgColor": "bg-ai-purple-50"},
        {"id": "system", "name": "Système", "description": "Gère les messages système et les erreurs.",
         "color": "bg-gray-500", "textColor": "text-gray-700", "bgColor": "bg-gray-50"},
    ]
    agents_collection.insert_many(agents_data)
    logger.info(f"{len(agents_data)} agents insérés dans la base de données.")

    # 2. Initialisation des messages système
    messages_data = [
        {"id": "initial_message",
         "content": "Bonjour ! Je suis votre assistant IA pour l'analyse de données. Je coordonne une équipe d'agents spécialisés pour vous aider à analyser vos données et créer des modèles. Comment puis-je vous aider aujourd'hui ?",
         "sender": "system", "agentType": "chef-projet", "messageType": "text"}
    ]
    messages_collection.insert_many(messages_data)
    logger.info(f"{len(messages_data)} messages système insérés dans la base de données.")

    client.close()
    logger.info("Base de données initialisée avec succès. Connexion fermée.")


if __name__ == '__main__':
    initialize_database()