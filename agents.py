import asyncio
import hashlib
import json
import logging
import os
from typing import Optional
import pandas as pd
import requests
from pycaret.classification import setup as class_setup, compare_models as class_compare, tune_model as class_tune, \
    finalize_model as class_finalize, save_model as class_save
from pycaret.regression import setup as reg_setup, compare_models as reg_compare, tune_model as reg_tune, \
    finalize_model as reg_finalize, save_model as reg_save
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour, OneShotBehaviour
from spade.message import Message
import numpy as np
from pymongo import MongoClient
from bson import ObjectId
from datetime import datetime
import uuid

# Configuration du logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Dossiers
DATA_DIR = os.path.join(os.getcwd(), "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
MODEL_DIR = os.path.join(DATA_DIR, "models")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Configuration de MongoDB
client = None
db = None


def ollama_chat(prompt: str, model: str = "llama2") -> Optional[str]:
    url = "http://localhost:11434/api/generate"
    payload = {"model": model, "prompt": prompt, "stream": False}
    try:
        response = requests.post(url, json=payload, timeout=60)
        if response.status_code == 200:
            return response.json().get("response", "Analyse complétée")
        else:
            return "Analyse par IA temporairement indisponible"
    except requests.exceptions.RequestException as e:
        logger.error(f"Erreur de requête Ollama: {e}")
        return None


class InterfaceAgent(Agent):
    def __init__(self, jid, password, queue):
        super().__init__(jid, password)
        self.queue = queue

    class BroadcastBehaviour(CyclicBehaviour):
        async def run(self):
            try:
                msg = await self.receive(timeout=10)
                if msg:
                    logger.info(f"📤 InterfaceAgent reçoit un message: {msg.body}")
                    await self.agent.queue.put(msg.body)
            except Exception as e:
                logger.error(f"Erreur dans InterfaceAgent : {e}")

    async def setup(self):
        logger.info(f"InterfaceAgent {self.jid} démarré.")
        self.add_behaviour(self.BroadcastBehaviour())


class ChefAgent(Agent):
    files_collection = None
    file_contexts_collection = None
    models_collection = None

    class ChefBehaviour(OneShotBehaviour):
        async def run(self):
            try:
                msg = await self.receive(timeout=60)
                if msg:
                    data = json.loads(msg.body)
                    prompt = data.get("prompt")
                    file_context_id = data.get("file_context_id")
                    conversation_id = data.get("conversation_id")
                    existing_model = data.get("existing_model", False)

                    # Vérifier si on utilise un modèle existant
                    if existing_model and self.agent.models_collection:
                        model = self.agent.models_collection.find_one(
                            {"file_context_id": ObjectId(file_context_id)}
                        )

                        if model:
                            # Utiliser le modèle existant pour l'analyse
                            response_msg = Message(to="interface@localhost")
                            response_msg.body = json.dumps({
                                "type": "final_response",
                                "conversation_id": data.get("conversation_id"),
                                "content": f"Analyse avec modèle existant: {prompt}",
                                "agent": "chef-projet"
                            })
                            await self.send(response_msg)
                            return

                    if not self.agent.file_contexts_collection:
                        await self.send_error_message("Connexion BD non prête.", conversation_id)
                        return

                    # Récupérer le contexte depuis la BD
                    file_context = self.agent.file_contexts_collection.find_one(
                        {"_id": ObjectId(file_context_id)}
                    )
                    if not file_context:
                        await self.send_error_message("Contexte de fichier non trouvé.", conversation_id)
                        return

                    target = file_context.get("target")
                    columns = file_context.get("columns", [])
                    file_id = file_context.get("file_id")

                    # Si aucune cible, demander à Ollama
                    if not target:
                        logger.info("Identification automatique de la variable cible...")
                        file_doc = self.agent.files_collection.find_one({"_id": ObjectId(file_id)})
                        file_name = file_doc.get("name", "fichier") if file_doc else "fichier"

                        ollama_prompt = f"Dataset: {file_name}, Columns: {', '.join(columns)}, User request: {prompt}. Identify the most appropriate target variable for machine learning. Respond ONLY with the column name."
                        response = ollama_chat(ollama_prompt)
                        if response and response.strip() in columns:
                            target = response.strip()
                            logger.info(f"Ollama a identifié la variable cible : {target}")

                            # Mettre à jour le contexte
                            self.agent.file_contexts_collection.update_one(
                                {"_id": ObjectId(file_context_id)},
                                {"$set": {"target": target, "updated_at": datetime.now()}}
                            )
                        else:
                            await self.send_error_message("Impossible d'identifier une variable cible appropriée.",
                                                          conversation_id)
                            return

                    # Mettre à jour le statut du contexte
                    self.agent.file_contexts_collection.update_one(
                        {"_id": ObjectId(file_context_id)},
                        {"$set": {"status": "processing", "updated_at": datetime.now()}}
                    )

                    # 1. Envoyer à l'Ingénieur de Données
                    msg_ing = Message(to="ingenieur@localhost")
                    msg_ing.body = json.dumps({
                        "file_context_id": file_context_id,
                        "file_id": str(file_id),
                        "target": target,
                        "conversation_id": conversation_id
                    })
                    await self.send(msg_ing)

                    # 2. Attendre la réponse de l'Ingénieur de Données
                    reply_ing = await self.receive(timeout=120)
                    if not reply_ing:
                        await self.send_error_message("Timeout: Ingénieur de données", conversation_id)
                        return

                    reply_data = json.loads(reply_ing.body)
                    if not reply_data.get("success"):
                        await self.send_error_message(f"Échec prétraitement: {reply_data.get('error')}",
                                                      conversation_id)
                        return

                    processed_file_path = reply_data.get("processed_file_path")

                    # 3. Envoyer aux autres agents en parallèle
                    msg_vis = Message(to="visualisateur@localhost")
                    msg_vis.body = json.dumps({
                        "file_context_id": file_context_id,
                        "file_path": processed_file_path,
                        "target": target,
                        "conversation_id": conversation_id
                    })
                    await self.send(msg_vis)

                    msg_mod = Message(to="modeleur@localhost")
                    msg_mod.body = json.dumps({
                        "file_context_id": file_context_id,
                        "file_path": processed_file_path,
                        "target": target,
                        "conversation_id": conversation_id
                    })
                    await self.send(msg_mod)

                    # 4. Attendre les résultats
                    results = await asyncio.gather(
                        self.receive(timeout=120),
                        self.receive(timeout=240),
                        return_exceptions=True
                    )

                    viz_data = {}
                    model_data = {}

                    for result in results:
                        if isinstance(result, Exception):
                            continue
                        result_data = json.loads(result.body)
                        if result_data.get("from") == "visualisateur":
                            viz_data = result_data
                        elif result_data.get("from") == "modeleur":
                            model_data = result_data

                    # 5. Préparer la réponse finale
                    final_response = {
                        "type": "final_response",
                        "conversation_id": conversation_id,
                        "content": self.format_results(prompt, model_data),
                        "visualizations": viz_data.get("viz", []),
                        "agent": "chef-projet"
                    }

                    # Mettre à jour le statut final
                    self.agent.file_contexts_collection.update_one(
                        {"_id": ObjectId(file_context_id)},
                        {"$set": {"status": "completed", "updated_at": datetime.now()}}
                    )

                    # Envoyer la réponse
                    final_msg = Message(to="interface@localhost")
                    final_msg.body = json.dumps(final_response)
                    await self.send(final_msg)

            except Exception as e:
                logger.error(f"Erreur dans ChefAgent : {e}")
                conversation_id = data.get("conversation_id") if 'data' in locals() else None
                await self.send_error_message(f"Erreur interne: {str(e)}", conversation_id)

        def format_results(self, prompt, model_data):
            results = model_data.get("results", {})
            if not results:
                return f"Analyse de '{prompt}' terminée. Aucun résultat de modèle disponible."

            best_model = results.get("best_model", "N/A")
            metrics = results.get("metrics", {})

            return f"Analyse de '{prompt}' terminée. Meilleur modèle: {best_model}. Performance: {json.dumps(metrics)}"

        async def send_error_message(self, content, conversation_id=None):
            error_msg = Message(to="interface@localhost")
            error_msg.body = json.dumps({
                "type": "error",
                "message": content,
                "agent": "system",
                "conversation_id": conversation_id
            })
            await self.send(error_msg)

    async def setup(self):
        logger.info(f"ChefAgent {self.jid} démarré.")
        self.add_behaviour(self.ChefBehaviour())


class IngenieurDonneesAgent(Agent):
    files_collection = None
    file_contexts_collection = None

    class IngenieurBehaviour(OneShotBehaviour):
        async def run(self):
            try:
                msg = await self.receive(timeout=120)
                if msg:
                    data = json.loads(msg.body)
                    file_context_id = data.get("file_context_id")
                    file_id = data.get("file_id")
                    conversation_id = data.get("conversation_id")

                    if not self.agent.files_collection:
                        reply = msg.make_reply()
                        reply.body = json.dumps({
                            "from": "ingenieur",
                            "success": False,
                            "error": "Database connection not ready.",
                            "conversation_id": conversation_id
                        })
                        await self.send(reply)
                        return

                    file_doc = self.agent.files_collection.find_one({"_id": ObjectId(file_id)})
                    if not file_doc:
                        reply = msg.make_reply()
                        reply.body = json.dumps({
                            "from": "ingenieur",
                            "success": False,
                            "error": "File not found in DB.",
                            "conversation_id": conversation_id
                        })
                        await self.send(reply)
                        return

                    # Charger et prétraiter les données
                    file_path = file_doc["file_path"]
                    df = pd.read_csv(file_path) if file_path.endswith('.csv') else pd.read_excel(file_path)

                    # Prétraitement
                    df = df.dropna(how='all')
                    for col in df.columns:
                        if df[col].isnull().sum() > 0:
                            if pd.api.types.is_numeric_dtype(df[col]):
                                df[col].fillna(df[col].median(), inplace=True)
                            else:
                                df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown",
                                               inplace=True)

                    # Normalisation des données numériques
                    numeric_cols = df.select_dtypes(include=np.number).columns
                    if len(numeric_cols) > 0:
                        df[numeric_cols] = df[numeric_cols].apply(
                            lambda x: (x - x.mean()) / x.std() if x.std() != 0 else x)

                    # Sauvegarder les données traitées
                    processed_filename = f"processed_{file_context_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    processed_file_path = os.path.join(PROCESSED_DIR, processed_filename)
                    df.to_csv(processed_file_path, index=False)

                    # Mettre à jour le contexte avec le chemin des données traitées
                    if self.agent.file_contexts_collection:
                        self.agent.file_contexts_collection.update_one(
                            {"_id": ObjectId(file_context_id)},
                            {"$set": {"processed_data_path": processed_file_path, "updated_at": datetime.now()}}
                        )

                    reply = msg.make_reply()
                    reply.body = json.dumps({
                        "from": "ingenieur",
                        "success": True,
                        "processed_file_path": processed_file_path,
                        "message": "Données prétraitées avec succès",
                        "conversation_id": conversation_id
                    })
                    await self.send(reply)

            except Exception as e:
                logger.error(f"Erreur dans IngenieurDonneesAgent: {e}")
                reply = msg.make_reply()
                reply.body = json.dumps({
                    "from": "ingenieur",
                    "success": False,
                    "error": str(e),
                    "conversation_id": data.get("conversation_id") if 'data' in locals() else None
                })
                await self.send(reply)

    async def setup(self):
        logger.info(f"IngenieurDonneesAgent {self.jid} démarré.")
        self.add_behaviour(self.IngenieurBehaviour())


class VisualisateurAgent(Agent):
    class VisualisateurBehaviour(OneShotBehaviour):
        async def run(self):
            try:
                msg = await self.receive(timeout=120)
                if msg:
                    data = json.loads(msg.body)
                    file_path = data.get("file_path")
                    conversation_id = data.get("conversation_id")

                    df = pd.read_csv(file_path)
                    viz_data = []

                    # Générer des visualisations pour les colonnes numériques
                    numeric_cols = df.select_dtypes(include=np.number).columns
                    for i, col in enumerate(numeric_cols[:3]):  # Limiter à 3 visualisations
                        if i >= 3:
                            break

                        viz_data.append({
                            "id": f"viz-{i + 1}",
                            "type": "chart",
                            "chartType": "bar",
                            "title": f"Distribution de {col}",
                            "data": {
                                "labels": df[col].value_counts().index.tolist(),
                                "datasets": [{
                                    "label": f"Fréquence de {col}",
                                    "data": df[col].value_counts().values.tolist(),
                                    "backgroundColor": f"rgba({59 * i}, {130 * i}, {246 * i}, 0.8)"
                                }]
                            }
                        })

                    reply = msg.make_reply()
                    reply.body = json.dumps({
                        "from": "visualisateur",
                        "viz": viz_data,
                        "conversation_id": conversation_id
                    })
                    await self.send(reply)
            except Exception as e:
                logger.error(f"Erreur dans VisualisateurAgent: {e}")
                reply = msg.make_reply()
                reply.body = json.dumps({
                    "from": "visualisateur",
                    "viz": [],
                    "error": str(e),
                    "conversation_id": data.get("conversation_id") if 'data' in locals() else None
                })
                await self.send(reply)

    async def setup(self):
        logger.info(f"VisualisateurAgent {self.jid} démarré.")
        self.add_behaviour(self.VisualisateurBehaviour())


class ModelisateurMLAgent(Agent):
    class ModelBehaviour(OneShotBehaviour):
        async def run(self):
            try:
                msg = await self.receive(timeout=300)
                if msg:
                    data = json.loads(msg.body)
                    file_path = data.get("file_path")
                    target = data.get("target")
                    conversation_id = data.get("conversation_id")

                    df = pd.read_csv(file_path)

                    if not target or target not in df.columns:
                        raise ValueError("Variable cible non trouvée dans le jeu de données.")

                    model_filename = f"best_model_{hashlib.sha1(file_path.encode()).hexdigest()}.pkl"
                    model_path = os.path.join(MODEL_DIR, model_filename)

                    results = {}

                    try:
                        if df[target].nunique() <= 20 and df[target].nunique() > 1:
                            # Classification
                            exp = class_setup(df, target=target, silent=True, html=False, verbose=False)
                            best = class_compare()
                            tuned = class_tune(best)
                            final_model = class_finalize(tuned)
                            class_save(final_model, model_path)

                            metrics_df = exp.pull()
                            metrics = metrics_df.iloc[0].to_dict() if not metrics_df.empty else {}
                            results = {"best_model": str(best), "metrics": metrics, "type": "classification"}
                        else:
                            # Régression
                            exp = reg_setup(df, target=target, silent=True, html=False, verbose=False)
                            best = reg_compare()
                            tuned = reg_tune(best)
                            final_model = reg_finalize(tuned)
                            reg_save(final_model, model_path)

                            metrics_df = exp.pull()
                            metrics = metrics_df.iloc[0].to_dict() if not metrics_df.empty else {}
                            results = {"best_model": str(best), "metrics": metrics, "type": "regression"}

                    except Exception as e:
                        logger.error(f"Erreur lors de l'entraînement: {e}")
                        results = {"error": str(e)}

                    reply = msg.make_reply()
                    reply.body = json.dumps({
                        "from": "modeleur",
                        "results": results,
                        "conversation_id": conversation_id
                    })
                    await self.send(reply)
            except Exception as e:
                logger.error(f"Erreur dans ModelBehaviour: {e}")
                reply = msg.make_reply()
                reply.body = json.dumps({
                    "from": "modeleur",
                    "results": {},
                    "error": str(e),
                    "conversation_id": data.get("conversation_id") if 'data' in locals() else None
                })
                await self.send(reply)

    async def setup(self):
        logger.info(f"ModelisateurMLAgent {self.jid} démarré.")
        self.add_behaviour(self.ModelBehaviour())


async def start_agents(interface_agent: InterfaceAgent, chef_agent: ChefAgent, db):
    # Configuration des collections pour les agents
    ChefAgent.files_collection = db.files
    ChefAgent.file_contexts_collection = db.file_contexts
    IngenieurDonneesAgent.files_collection = db.files
    IngenieurDonneesAgent.file_contexts_collection = db.file_contexts

    agents = [
        interface_agent,
        chef_agent,
        IngenieurDonneesAgent("ingenieur@localhost", "1234"),
        VisualisateurAgent("visualisateur@localhost", "1234"),
        ModelisateurMLAgent("modeleur@localhost", "1234")
    ]

    await asyncio.gather(*(agent.start(auto_register=True) for agent in agents))
    return agents