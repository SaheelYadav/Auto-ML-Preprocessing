import os
import pandas as pd
import shutil
from pathlib import Path
from typing import Optional, List
import json

class FileUtils:
    """
    Utility functions for file operations
    """
    
    @staticmethod
    def ensure_directory_exists(directory_path: str) -> None:
        """
        Ensure that a directory exists, create it if it doesn't
        
        Args:
            directory_path: Path to the directory
        """
        Path(directory_path).mkdir(parents=True, exist_ok=True)
    
    @staticmethod
    def save_dataframe(df: pd.DataFrame, file_path: str, index: bool = False) -> str:
        """
        Save a DataFrame to CSV file
        
        Args:
            df: DataFrame to save
            file_path: Path where to save the file
            index: Whether to save the index
            
        Returns:
            Path where file was saved
        """
        # Ensure directory exists
        FileUtils.ensure_directory_exists(os.path.dirname(file_path))
        
        # Save DataFrame
        df.to_csv(file_path, index=index)
        return file_path
    
    @staticmethod
    def load_dataframe(file_path: str, **kwargs) -> pd.DataFrame:
        """
        Load a DataFrame from CSV file
        
        Args:
            file_path: Path to the CSV file
            **kwargs: Additional arguments for pd.read_csv
            
        Returns:
            Loaded DataFrame
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        return pd.read_csv(file_path, **kwargs)
    
    @staticmethod
    def clean_filename(filename: str) -> str:
        """
        Clean a filename by removing invalid characters
        
        Args:
            filename: Original filename
            
        Returns:
            Cleaned filename
        """
        # Remove or replace invalid characters
        invalid_chars = '<>:"/\\|?*'
        for char in invalid_chars:
            filename = filename.replace(char, '_')
        
        # Remove extra spaces and convert to lowercase
        filename = filename.strip().lower()
        
        # Ensure it's not empty
        if not filename:
            filename = "unnamed_file"
        
        return filename
    
    @staticmethod
    def get_file_size(file_path: str) -> int:
        """
        Get the size of a file in bytes
        
        Args:
            file_path: Path to the file
            
        Returns:
            File size in bytes
        """
        if not os.path.exists(file_path):
            return 0
        
        return os.path.getsize(file_path)
    
    @staticmethod
    def format_file_size(size_bytes: int) -> str:
        """
        Format file size in human-readable format
        
        Args:
            size_bytes: Size in bytes
            
        Returns:
            Formatted size string
        """
        if size_bytes == 0:
            return "0 B"
        
        size_names = ["B", "KB", "MB", "GB", "TB"]
        i = 0
        size = float(size_bytes)
        
        while size >= 1024.0 and i < len(size_names) - 1:
            size /= 1024.0
            i += 1
        
        return f"{size:.2f} {size_names[i]}"
    
    @staticmethod
    def delete_file(file_path: str) -> bool:
        """
        Delete a file safely
        
        Args:
            file_path: Path to the file to delete
            
        Returns:
            True if file was deleted, False otherwise
        """
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                return True
            return False
        except Exception:
            return False
    
    @staticmethod
    def copy_file(source_path: str, destination_path: str) -> bool:
        """
        Copy a file from source to destination
        
        Args:
            source_path: Path to the source file
            destination_path: Path to the destination
            
        Returns:
            True if copy was successful, False otherwise
        """
        try:
            # Ensure destination directory exists
            FileUtils.ensure_directory_exists(os.path.dirname(destination_path))
            
            # Copy file
            shutil.copy2(source_path, destination_path)
            return True
        except Exception:
            return False
    
    @staticmethod
    def move_file(source_path: str, destination_path: str) -> bool:
        """
        Move a file from source to destination
        
        Args:
            source_path: Path to the source file
            destination_path: Path to the destination
            
        Returns:
            True if move was successful, False otherwise
        """
        try:
            # Ensure destination directory exists
            FileUtils.ensure_directory_exists(os.path.dirname(destination_path))
            
            # Move file
            shutil.move(source_path, destination_path)
            return True
        except Exception:
            return False
    
    @staticmethod
    def list_files(directory_path: str, extension: Optional[str] = None) -> List[str]:
        """
        List files in a directory
        
        Args:
            directory_path: Path to the directory
            extension: Optional file extension filter (e.g., '.csv')
            
        Returns:
            List of file paths
        """
        if not os.path.exists(directory_path):
            return []
        
        files = []
        for file_path in Path(directory_path).iterdir():
            if file_path.is_file():
                if extension is None or file_path.suffix.lower() == extension.lower():
                    files.append(str(file_path))
        
        return sorted(files)
    
    @staticmethod
    def save_json(data: dict, file_path: str) -> str:
        """
        Save data to JSON file
        
        Args:
            data: Dictionary to save
            file_path: Path where to save the JSON file
            
        Returns:
            Path where file was saved
        """
        # Ensure directory exists
        FileUtils.ensure_directory_exists(os.path.dirname(file_path))
        
        # Save JSON
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        return file_path
    
    @staticmethod
    def load_json(file_path: str) -> dict:
        """
        Load data from JSON file
        
        Args:
            file_path: Path to the JSON file
            
        Returns:
            Loaded dictionary
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
        
        with open(file_path, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def validate_csv_file(file_path: str) -> dict:
        """
        Validate a CSV file and return metadata
        
        Args:
            file_path: Path to the CSV file
            
        Returns:
            Dictionary with validation results and metadata
        """
        try:
            # Check if file exists
            if not os.path.exists(file_path):
                return {"valid": False, "error": "File does not exist"}
            
            # Check file size
            file_size = FileUtils.get_file_size(file_path)
            if file_size == 0:
                return {"valid": False, "error": "File is empty"}
            
            # Try to read the CSV
            df = pd.read_csv(file_path, nrows=5)  # Read only first 5 rows for validation
            
            # Get basic info
            metadata = {
                "valid": True,
                "file_size": file_size,
                "file_size_formatted": FileUtils.format_file_size(file_size),
                "columns": list(df.columns),
                "n_columns": len(df.columns),
                "sample_rows": df.head().to_dict('records')
            }
            
            return metadata
            
        except Exception as e:
            return {"valid": False, "error": str(e)}
    
    @staticmethod
    def cleanup_old_files(directory_path: str, max_age_days: int = 7) -> int:
        """
        Clean up old files in a directory
        
        Args:
            directory_path: Path to the directory
            max_age_days: Maximum age of files in days
            
        Returns:
            Number of files deleted
        """
        import time
        
        if not os.path.exists(directory_path):
            return 0
        
        current_time = time.time()
        max_age_seconds = max_age_days * 24 * 60 * 60
        deleted_count = 0
        
        for file_path in Path(directory_path).iterdir():
            if file_path.is_file():
                file_age = current_time - file_path.stat().st_mtime
                
                if file_age > max_age_seconds:
                    try:
                        file_path.unlink()
                        deleted_count += 1
                    except Exception:
                        pass
        
        return deleted_count
