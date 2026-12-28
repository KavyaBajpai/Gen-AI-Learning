from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class Student(BaseModel):
    name: str = "kavya"
    age: Optional[int] = None
    roll_no: Optional[int] = 1
    cgpa: float = Field(gt=0, lt=10, default = 5, description= "marks of student")

new_student = {'name': "sushil", 'age': 23, 'cgpa': 10}

student = Student(**new_student)

print((student))