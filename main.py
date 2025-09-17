import asyncio
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, WebSocket, WebSocketDisconnect, HTTPException, Query, Depends
from fastapi.middleware.cors import CORSMiddleware
from spade.message import Message
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from pymongo.database import Database
from bson import ObjectId

# Importer les agents et les fonctions du fichier agents.py
from agents import start_agents, InterfaceAgent, ChefAgent

# Configuration du logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Configuration de MongoDB et des objets globaux
MONGO_URI = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
client: Optional[MongoClient] = None
interface_agent: Optional[InterfaceAgent] = None  # Déclaré en tant que variable globale ici
broadcast_queue = asyncio.Queue()


class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)
        logger.info(f"Nouvelle connexion WebSocket. Total: {len(self.active_connections)}")

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)
        logger.info(f"Déconnexion WebSocket. Total: {len(self.active_connections)}")

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except Exception as e:
                logger.error(f"Erreur lors de l'envoi au WebSocket: {e}")
                self.disconnect(connection)


# Tâche pour traiter les messages de la file d'attente
async def process_queue():
    while True:
        try:
            message = await broadcast_queue.get()
            logger.info(f"Message à diffuser: {message}")

            # Parser le message pour extraire les informations
            try:
                message_data = json.loads(message)
                # Diffuser le message à tous les WebSockets connectés
                await manager.broadcast(message)
            except json.JSONDecodeError:
                logger.error(f"Message JSON invalide: {message}")

            broadcast_queue.task_done()
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Erreur dans process_queue: {e}")


manager = ConnectionManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global client, interface_agent
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        logger.info("✅ Connexion à MongoDB réussie. Début de la fonction lifespan.")

        # Initialisation des agents Spade avec les collections
        db = client.data_analysis_db

        # Créer les collections si elles n'existent pas
        if 'files' not in db.list_collection_names():
            db.create_collection('files')
        if 'file_contexts' not in db.list_collection_names():
            db.create_collection('file_contexts')
        if 'conversations' not in db.list_collection_names():
            db.create_collection('conversations')
        if 'messages' not in db.list_collection_names():
            db.create_collection('messages')

        interface_agent = InterfaceAgent("interface@localhost", "1234", queue=broadcast_queue)
        chef_agent = ChefAgent("chefagent@localhost", "1234")

        # Démarrer les agents avec la base de données
        agents = await start_agents(interface_agent, chef_agent, db)

        # Démarrage de la tâche de diffusion des messages
        broadcaster_task = asyncio.create_task(process_queue())

        logger.info("✅ Tous les agents et services sont démarrés")
        yield  # L'application démarre

    except ConnectionFailure as e:
        logger.error(f"❌ Échec de la connexion à MongoDB: {e}")
        raise HTTPException(status_code=500, detail="Échec de la connexion à la base de données.")
    except Exception as e:
        logger.error(f"❌ Erreur lors du démarrage: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur lors de l'initialisation: {str(e)}")
    finally:
        # Arrêt des agents et de la tâche de diffusion
        logger.info("🛑 Arrêt des services...")
        if "agents" in locals():
            for agent in agents:
                try:
                    await agent.stop()
                    logger.info(f"✅ Agent {agent.jid} arrêté")
                except Exception as e:
                    logger.error(f"❌ Erreur lors de l'arrêt de l'agent {agent.jid}: {e}")

        if "broadcaster_task" in locals():
            broadcaster_task.cancel()
            try:
                await broadcaster_task
            except asyncio.CancelledError:
                logger.info("✅ Tâche de diffusion arrêtée")
            except Exception as e:
                logger.error(f"❌ Erreur lors de l'arrêt de la tâche de diffusion: {e}")

        # Fermeture de la connexion MongoDB
        if client:
            client.close()
            logger.info("✅ Connexion à MongoDB fermée.")


# Dépendance pour la base de données
def get_db():
    if client is None:
        logger.error("⚠️ Client MongoDB non initialisé dans get_db()")
        raise HTTPException(
            status_code=503,
            detail="Service indisponible. La connexion à la base de données n'est pas prête.",
        )
    return client.data_analysis_db


# Déclaration de l'application FastAPI avec lifespan
app = FastAPI(lifespan=lifespan)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload")
async def upload_data(file: UploadFile = File(...), db: Database = Depends(get_db)):
    files_collection = db.files

    if not file.filename.endswith((".csv", ".xls", ".xlsx")):
        raise HTTPException(status_code=400, detail="Seuls les fichiers CSV, XLS, XLSX sont acceptés.")

    file_path = os.path.join("data", file.filename)
    try:
        os.makedirs("data", exist_ok=True)
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)

        import pandas as pd

        df = pd.read_csv(file_path) if file.filename.endswith(".csv") else pd.read_excel(file_path)
        columns = df.columns.tolist()

        file_id = str(
            files_collection.insert_one(
                {
                    "name": file.filename,
                    "file_path": file_path,
                    "columns": columns,
                    "target": None,
                    "status": "uploaded",
                }
            ).inserted_id
        )

        return {"status": "uploaded", "file_id": file_id, "file_name": file.filename, "columns": columns}
    except Exception as e:
        logger.error(f"Erreur lors du traitement du fichier : {str(e)}")
        raise HTTPException(status_code=500, detail=f"Erreur serveur lors du traitement du fichier : {str(e)}")


@app.post("/validate-upload")
async def validate_upload(file_id: str = Query(...), target: Optional[str] = Query(None), db: Database = Depends(get_db)):
    files_collection = db.files
    file_contexts_collection = db.file_contexts
    conversations_collection = db.conversations

    file_doc = files_collection.find_one({"_id": ObjectId(file_id)})
    if file_doc is None:
        raise HTTPException(status_code=404, detail="Fichier non trouvé.")

    # Mettre à jour le statut du fichier
    files_collection.update_one(
        {"_id": ObjectId(file_id)},
        {"$set": {"target": target, "status": "validated"}}
    )

    # Créer une nouvelle conversation
    conversation = {
        "file_id": ObjectId(file_id),
        "messages": [],
        "created_at": datetime.now(),
        "updated_at": datetime.now(),
        "status": "active"
    }
    conversation_result = conversations_collection.insert_one(conversation)
    conversation_id = conversation_result.inserted_id

    # Créer le contexte de fichier
    file_context = {
        "file_id": ObjectId(file_id),
        "name": file_doc["name"],
        "columns": file_doc["columns"],
        "target": target,
        "status": "validated",
        "conversation_id": conversation_id,
        "created_at": datetime.now(),
        "updated_at": datetime.now(),
        "processed_data_path": None,
        "model_path": None
    }
    file_context_result = file_contexts_collection.insert_one(file_context)
    file_context_id = file_context_result.inserted_id

    # CORRECTION: Bien retourner file_context_id et conversation_id
    return {
        "status": "validated",
        "file_id": str(file_doc["_id"]),
        "file_context_id": str(file_context_id),  # IMPORTANT: bien retourner cet ID
        "conversation_id": str(conversation_id),  # IMPORTANT: bien retourner cet ID
        "file_name": file_doc["name"],
        "target": target,
        "columns": file_doc["columns"],
        "message": f"Fichier validé avec {'la variable cible ' + target if target else 'aucune variable cible'}",
    }


@app.get("/conversations")
async def get_conversations(db: Database = Depends(get_db)):
    conversations_collection = db.conversations
    conversations = []

    for conv in conversations_collection.find().sort("updated_at", -1):
        conversations.append({
            "id": str(conv["_id"]),
            "file_id": str(conv["file_id"]),
            "file_context_id": str(conv.get("file_context_id", "")),
            "title": conv.get("title", "Sans titre"),
            "message_count": len(conv.get("messages", [])),
            "created_at": conv["created_at"],
            "updated_at": conv["updated_at"],
            "status": conv.get("status", "active")
        })

    return conversations


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str, db: Database = Depends(get_db)):
    conversations_collection = db.conversations
    conversation = conversations_collection.find_one({"_id": ObjectId(conversation_id)})

    if not conversation:
        raise HTTPException(status_code=404, detail="Conversation non trouvée")

    return {
        "id": str(conversation["_id"]),
        "file_id": str(conversation["file_id"]),
        "file_context_id": str(conversation.get("file_context_id", "")),
        "title": conversation.get("title", "Sans titre"),
        "messages": conversation.get("messages", []),
        "created_at": conversation["created_at"],
        "updated_at": conversation["updated_at"],
        "status": conversation.get("status", "active")
    }


@app.get("/file-contexts/{file_context_id}")
async def get_file_context(file_context_id: str, db: Database = Depends(get_db)):
    file_contexts_collection = db.file_contexts
    file_context = file_contexts_collection.find_one({"_id": ObjectId(file_context_id)})

    if not file_context:
        raise HTTPException(status_code=404, detail="Contexte de fichier non trouvé")

    return {
        "id": str(file_context["_id"]),
        "file_id": str(file_context["file_id"]),
        "name": file_context["name"],
        "columns": file_context["columns"],
        "target": file_context.get("target"),
        "status": file_context.get("status"),
        "processed_data_path": file_context.get("processed_data_path"),
        "model_path": file_context.get("model_path")
    }


@app.get("/files")
async def get_uploaded_files(db: Database = Depends(get_db)):
    files_collection = db.files
    files = []

    for file in files_collection.find().sort("uploaded_at", -1):
        files.append({
            "id": str(file["_id"]),
            "name": file["name"],
            "size": os.path.getsize(file["file_path"]) if os.path.exists(file["file_path"]) else 0,
            "status": file.get("status", "uploaded"),
            "uploaded_at": file.get("uploaded_at", datetime.now()),
            "columns": file.get("columns", [])
        })

    return files


@app.post("/conversations/new")
async def create_new_conversation(request: dict, db: Database = Depends(get_db)):
    files_collection = db.files
    conversations_collection = db.conversations
    file_contexts_collection = db.file_contexts

    file_id = request.get("file_id")
    file_doc = files_collection.find_one({"_id": ObjectId(file_id)})

    if not file_doc:
        raise HTTPException(status_code=404, detail="Fichier non trouvé")

    # Créer un nouveau contexte de fichier
    file_context = {
        "file_id": ObjectId(file_id),
        "name": file_doc["name"],
        "columns": file_doc["columns"],
        "target": file_doc.get("target"),
        "status": "validated",
        "created_at": datetime.now(),
        "updated_at": datetime.now()
    }
    file_context_result = file_contexts_collection.insert_one(file_context)
    file_context_id = file_context_result.inserted_id

    # Créer une nouvelle conversation
    conversation = {
        "file_id": ObjectId(file_id),
        "file_context_id": file_context_id,
        "title": f"Analysis - {file_doc['name']} - {datetime.now().strftime('%d/%m/%Y')}",
        "messages": [],
        "created_at": datetime.now(),
        "updated_at": datetime.now(),
        "status": "active"
    }
    conversation_result = conversations_collection.insert_one(conversation)
    conversation_id = conversation_result.inserted_id

    # Récupérer la conversation créée
    new_conversation = conversations_collection.find_one({"_id": conversation_id})

    return {
        "id": str(new_conversation["_id"]),
        "file_id": str(new_conversation["file_id"]),
        "file_context_id": str(new_conversation["file_context_id"]),
        "title": new_conversation["title"],
        "messages": new_conversation.get("messages", []),
        "created_at": new_conversation["created_at"],
        "updated_at": new_conversation["updated_at"]
    }


@app.websocket("/chat")
async def websocket_endpoint(websocket: WebSocket, db: Database = Depends(get_db)):
    global interface_agent

    file_contexts_collection = db.file_contexts
    conversations_collection = db.conversations

    await websocket.accept()

    try:
        file_context_id = websocket.query_params.get("file_context_id")
        if not file_context_id:
            await websocket.send_text(json.dumps({"type": "error", "message": "File context ID manquant"}))
            return

        file_context = file_contexts_collection.find_one({"_id": ObjectId(file_context_id)})
        if not file_context:
            await websocket.send_text(json.dumps({"type": "error", "message": "Contexte non trouvé"}))
            return

        # Vérifier si un modèle existe déjà
        models_collection = db.models
        existing_model = models_collection.find_one({"file_context_id": ObjectId(file_context_id)})

        if existing_model:
            await websocket.send_text(json.dumps({
                "type": "agent_response",
                "agent": "chef-projet",
                "content": f"✅ Modèle existant détecté pour {file_context['name']}. Prêt à analyser!",
                "messageType": "text"
            }))
        else:
            await websocket.send_text(json.dumps({
                "type": "agent_response",
                "agent": "chef-projet",
                "content": f"✅ Prêt à analyser {file_context['name']}. Je vais créer un nouveau modèle.",
                "messageType": "text"
            }))

        while True:
            data = await websocket.receive_text()
            msg_data = json.loads(data)

            prompt = msg_data.get("prompt")
            conversation_id = msg_data.get("conversation_id")

            if not prompt:
                await websocket.send_text(json.dumps({"type": "error", "message": "Prompt manquant"}))
                continue

            # Sauvegarder le message dans la conversation
            if conversation_id:
                user_message = {
                    "id": str(uuid.uuid4()),
                    "content": prompt,
                    "sender": "user",
                    "agent_type": None,
                    "message_type": "text",
                    "timestamp": datetime.now(),
                    "data": None
                }

                conversations_collection.update_one(
                    {"_id": ObjectId(conversation_id)},
                    {"$push": {"messages": user_message}, "$set": {"updated_at": datetime.now()}}
                )

            # Envoyer à l'agent chef
            msg = Message(to="chefagent@localhost")
            msg.sender = "interface@localhost"
            msg.body = json.dumps({
                "prompt": prompt,
                "file_context_id": file_context_id,
                "file_id": str(file_context["file_id"]),
                "file_name": file_context["name"],
                "target": file_context.get("target"),
                "columns": file_context.get("columns", []),
                "conversation_id": conversation_id,
                "existing_model": existing_model is not None
            })

            if interface_agent:
                await interface_agent.send(msg)
                await websocket.send_text(json.dumps({
                    "type": "acknowledgment",
                    "message": "Demande en traitement"
                }))
            else:
                await websocket.send_text(json.dumps({
                    "type": "error",
                    "message": "Système non prêt"
                }))

    except WebSocketDisconnect:
        logger.info("WebSocket déconnecté")
    except Exception as e:
        logger.error(f"Erreur WebSocket: {str(e)}")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="localhost", port=8000, reload=True)
