import os
import argparse
import asyncio
import logging
from src.core.pipeline import IngestionPipeline
from src.utils.logging_utils import setup_logging
from src.config.settings import settings

# Configure logging
logger = setup_logging(
    log_level=settings.app.log_level,
    log_file=settings.app.log_file,
    logger_name=__name__
)

async def run_ingestion(input_dir: str):
    """Run the ingestion pipeline on a directory"""
    if not os.path.isdir(input_dir):
        logger.error(f"Input directory not found: {input_dir}")
        return

    logger.info(f"Starting ingestion for directory: {input_dir}")
    
    # Initialize pipeline
    logger.info("Initializing pipeline...")
    pipeline = IngestionPipeline()
    logger.info("Pipeline initialized.")
    
    # Discover files
    logger.info("Discovering files...")
    files = pipeline.file_discovery.discover_files(input_dir)
    logger.info(f"Discovered {len(files)} files")
    
    # Process files
    if files:
        logger.info("Starting processing...")
        file_paths = [f['file_path'] for f in files]
        results = await pipeline.batch_process_files(file_paths)
        
        # Summary
        successful = len([r for r in results if r.get('status') == 'success'])
        skipped = len([r for r in results if r.get('status') == 'skipped'])
        failed = len([r for r in results if r.get('status') == 'error' or r.get('status') == 'failed'])
        
        logger.info(f"Ingestion complete. Successful: {successful}, Skipped: {skipped}, Failed: {failed}")
    else:
        logger.info("No supported files found in the directory.")

def run_interactive_query(pipeline):
    """Run interactive query loop"""
    print("\n=== DocuMind RAG Interface ===")
    print("Type 'exit' to quit.\n")
    while True:
        try:
            user_input = input("Ask a question: ")
            if user_input.lower() in ('exit', 'quit'):
                break
            if not user_input.strip():
                continue
            
            print("Thinking...")
            result = pipeline.process_query(user_input)
            print(f"\nAnswer:\n{result['answer']}\n")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")

def main():
    parser = argparse.ArgumentParser(description="DocuMind CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Ingest Command
    ingest_parser = subparsers.add_parser("ingest", help="Ingest documents from a directory")
    ingest_parser.add_argument("input_dir", help="Directory path to ingest")

    # Query Command
    query_parser = subparsers.add_parser("query", help="Query the knowledge base")
    query_parser.add_argument("question", nargs="?", help="The question to ask. If omitted, enters interactive mode.")

    # Start Command (Ingest + Interactive Query)
    start_parser = subparsers.add_parser("start", help="Ingest documents and then start interactive query")
    start_parser.add_argument("input_dir", help="Directory path to ingest")

    # Stats Command
    stats_parser = subparsers.add_parser("stats", help="Show ingestion statistics")

    args = parser.parse_args()

    # Handle commands
    if args.command == "ingest":
        asyncio.run(run_ingestion(args.input_dir))
    
    elif args.command == "start":
        # 1. Run Ingestion
        print(f"\n=== Starting Ingestion for {args.input_dir} ===\n")
        asyncio.run(run_ingestion(args.input_dir))
        
        # 2. Start Interactive Query
        print("\n=== Ingestion Complete. Starting Query Interface ===\n")
        try:
            from src.query.pipeline import QueryPipeline
            pipeline = QueryPipeline()
            run_interactive_query(pipeline)
        except Exception as e:
            logger.error(f"Failed to initialize query pipeline: {e}")
            print(f"Error: {e}")

    elif args.command == "query":
        try:
            from src.query.pipeline import QueryPipeline
            pipeline = QueryPipeline()
            
            if args.question:
                # Single query mode
                result = pipeline.process_query(args.question)
                print(f"\nAnswer:\n{result['answer']}\n")
            else:
                # Interactive mode
                run_interactive_query(pipeline)
        except Exception as e:
            logger.error(f"Failed to initialize query pipeline: {e}")
            print(f"Error: {e}")

    elif args.command == "stats":
        pipeline = IngestionPipeline()
        stats = pipeline.get_ingestion_stats()
        print("\nIngestion Statistics:")
        for key, value in stats.items():
            print(f"{key}: {value}")
            
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
