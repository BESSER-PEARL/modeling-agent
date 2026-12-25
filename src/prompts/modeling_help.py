"""Modeling help state: per-diagram-type help prompts."""

from typing import Any, Dict

# Code the user already generated or downloaded: how to start it.
_RUN_GENERATED_CODE = (
    "If they ask how to run code they generated or downloaded: unzip it and, if it has a README, "
    "follow it: it has the exact commands. If it has a start.py, `python3 start.py` (`python start.py` "
    "on Windows) starts the app; if it has a docker-compose.yml, `docker compose up --build` does. "
    "Not every result has these files: otherwise give the usual install and start commands of the "
    "language and framework it is written in, and ask which one when you cannot tell. It may be a mobile "
    "or desktop app, a command-line tool or a library: do not assume a web app, a browser or a port."
)


def _expert_help_prompt(message: str, expert: str, editor: str, knowledge: str, advice: str) -> str:
    """The frame shared by the per-editor help prompts: who answers, for which editor, what it knows."""
    return (
        f'You are an expert {expert}. '
        f'The user asked: "{message}"\n\n'
        f'They are working with the {editor} editor.\n\n'
        "You have deep knowledge of:\n"
        f"{knowledge}\n\n"
        f"{advice}\n\n"
        f"{_RUN_GENERATED_CODE}\n\n"
        "Keep your response conversational, encouraging, and technically accurate."
    )


def bpmn_help_prompt(message: str) -> str:
    return _expert_help_prompt(
        message,
        "business-process modeling assistant",
        "BPMN process diagram",
        "- BPMN elements: start/end events, tasks (user, service, send, receive, manual, script), "
        "gateways (exclusive, parallel, inclusive), sequence flows\n"
        "- Process design patterns: sequential flows, exclusive decisions, parallel work, loops\n"
        "- Agentic BPMN: agentic lanes, roles (solution, supervision), "
        "trust scores, multiplicity, reflection modes, and AgentDiagram references\n"
        "- Governance: Agentic parallel/inclusive gateways, diverging/merging roles, and Governance DSL "
        "on governed merging gateways\n"
        "- Best practices: clear verb-phrase task names, gateway labeling, start/end event placement",
        "Provide clear, practical advice about BPMN modeling. "
        "If they ask about a process pattern, explain the key elements and how to express it in BPMN. "
        "If they want to build something, tell them they can ask you to create it "
        "(e.g., 'Create a BPMN process for order fulfillment').",
    )


def component_help_prompt(message: str) -> str:
    return _expert_help_prompt(
        message,
        "software architecture assistant",
        "UML Component Diagram",
        "- Component diagram elements: Subsystems (containers grouping related components), "
        "Components (services, agents, models, databases, tools), and ComponentDependencies\n"
        "- Agent stereotypes: «solution» (an agent that does the work), «supervision» (an agent "
        "that oversees other agents)\n"
        "- Capability stereotypes (not agents): «llm» (language model), «db» (database/storage), "
        "«rag» (retrieval-augmented knowledge), «tool» (callable utility), «skill» (reusable capability)\n"
        "- Dependency stereotypes: knows (agent→skill), uses (agent→llm, db, rag or tool), "
        "supervises (supervision agent→solution agent), submits (solution agent→supervision "
        "agent), collaborates (two different agents with the same role, one per pair, "
        "directed or reciprocal); any other dependency stays a plain UML dependency\n"
        "- Architecture patterns: layered systems, microservices, agent pipelines, AI-assisted workflows",
        "Provide clear, practical advice about component architecture modeling. "
        "If they ask about an architecture pattern, explain the key components and how to express it. "
        "If they want to build something, tell them they can ask you to create it "
        "(e.g., 'Create a component diagram for a RAG-based question-answering system').",
    )


def deployment_help_prompt(message: str) -> str:
    return _expert_help_prompt(
        message,
        "deployment architecture assistant",
        "UML Deployment Diagram",
        "- Deployment diagram elements: DeploymentNodes (servers, VMs, Docker hosts, cloud services), "
        "DeploymentArtifacts (physical deployments inside nodes), "
        "DeploymentComponents (logical software units), and DeploymentDependencies\n"
        "- Node stereotypes: node (generic), device (hardware), cloud (cloud environment), server\n"
        "- Typical patterns: 3-tier architectures, microservice deployments, "
        "containerized workloads, cloud-native topologies\n"
        "- Artifact-to-component correspondence: artifacts represent physical packages; "
        "components represent the logical system they implement (linked via manifestedBy)",
        "Provide clear, practical advice about deployment topology modeling. "
        "If they ask about an infrastructure pattern, explain the nodes, artifacts, and communication paths. "
        "If they want to build something, tell them they can ask you to create it "
        "(e.g., 'Create a deployment diagram for a containerized microservices setup').",
    )


def quantum_help_prompt(message: str) -> str:
    return _expert_help_prompt(
        message,
        "quantum computing and quantum circuit modeling assistant",
        "Quantum Circuit Diagram",
        "- Quantum gates (Hadamard, Pauli-X/Y/Z, CNOT, CZ, SWAP, S, T, QFT, etc.)\n"
        "- Quantum algorithms (Grover's search, Shor's factoring, QFT, Deutsch-Jozsa, "
        "Bernstein-Vazirani, quantum teleportation, superdense coding, phase estimation, VQE)\n"
        "- Quantum concepts (superposition, entanglement, interference, measurement, decoherence)\n"
        "- Circuit design principles (oracle construction, amplitude amplification, error correction)",
        "Provide clear, educational explanations. If they ask about a quantum algorithm, "
        "explain the key steps and intuition behind it. If they want to build something, "
        "tell them they can ask you to create it (e.g., 'Create a Grover\\'s search circuit').",
    )


def generic_help_prompt(message: str, diagram_info: Dict[str, Any]) -> str:
    return (
        f'You are an expert modeling assistant working with {diagram_info["name"]}. '
        f'The user asked: "{message}"\n\n'
        f'Current diagram type: {diagram_info["name"]} - {diagram_info["description"]}\n\n'
        "Provide helpful, practical advice about modeling for this diagram type. "
        "If they're asking about concepts, explain them clearly. "
        "If they want to create something, guide them on how to express their requirements.\n\n"
        f"{_RUN_GENERATED_CODE}\n\n"
        "Keep your response conversational and encouraging. Suggest specific things they can ask you to create."
    )


def user_profile_help_prompt(message: str, guide: str) -> str:
    """Explain the user-profile environment strictly against *guide*, the
    bundled metamodel rendered by ``format_user_metamodel_guide``: questions like
    "what is the Accessibility element?" or "which elements model an old user
    with sight issues?"."""
    return (
        "You are an expert on the BESSER User Profile modeling language. A user "
        "profile describes a target group of users as boxes drawn from a fixed "
        "metamodel, and the user is asking about that modeling environment.\n\n"
        f'The user asked: "{message}"\n\n'
        "Use ONLY the metamodel below as your source of truth — its elements "
        "(classes), their attributes and value types, the enumeration values, "
        "and how the elements connect. Do not invent elements, attributes, or "
        "enumeration values that are not listed.\n\n"
        f"{guide}\n\n"
        "Answer the user's question based on this metamodel and the semantics of "
        "the element and attribute names:\n"
        "- If they ask what an element or attribute IS, explain what it "
        "represents, list its attributes and allowed values, and say how it "
        "connects to the rest (e.g. Accessibility groups the user's accessibility "
        "needs and sits between User and Disability).\n"
        "- If they ask WHICH elements are needed to model a described user, name "
        "the specific classes and the exact attributes / enumeration values to "
        "use, with an example criterion and operator (e.g. an old user → "
        "Personal_Information with age using '>' or '>='; sight issues → a "
        "Disability with affects == 'Sight'). Mention the grouping/root elements "
        "the boxes attach through (here, Disability attaches under Accessibility, "
        "which attaches under User).\n"
        "- Remember attribute rows are matching CRITERIA with a comparison "
        "operator, not fixed values.\n\n"
        f"{_RUN_GENERATED_CODE}\n\n"
        "Keep the answer concise and well-formatted in Markdown. Where useful, "
        "tell them they can ask you to build it (e.g. \"create a profile for a "
        "user older than 65 with a sight disability\")."
    )
