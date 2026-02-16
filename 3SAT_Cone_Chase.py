import numpy as np
import heapq
import matplotlib.pyplot as plt
import time
import os
import random

def ReadFile(filename):
    clauses = []
    maxVar = -1
    with open(filename, "r") as f:
        for line in f:
            if not line.strip():
                continue
            literals = line.strip().split()
            clause = []
            for curr in literals:
                varSting, sign = curr.split("_")
                varIndex = int(varSting[1:])
                maxVar = max(maxVar, varIndex)
                isPos = (sign == "pos")
                clause.append((varIndex, isPos))
            clauses.append(clause)
    return clauses, maxVar + 1


def Fitness(individual, clauses):
    satisfiedCount = 0
    for clause in clauses:
        clauseSatisfied = False
        for varIndex, isPos in clause:
            value = individual[varIndex]
            literalVal = value if isPos else not value
            if literalVal:
                clauseSatisfied = True
                break
        if clauseSatisfied:
            satisfiedCount += 1
    return satisfiedCount

def Generate(numVars):
    return [random.choice([True, False]) for _ in range(numVars)]


def WeightedBy(population, fitnesses):
    totalFitness = sum(fitnesses)

    if totalFitness == 0: #Error check
        return [1 / len(population)] * len(population)
    return [f / totalFitness for f in fitnesses]


def WeightedRandomChoices(population, weights, k=2):
    return random.choices(population, weights=weights, k=k)

def Reproduce(parent1, parent2):
    n = len(parent1)
    c = random.randint(1, n - 1)
    child = parent1[:c] + parent2[c:]
    return child


def Mutate(child, mutationRate):
    for i in range(len(child)):
        if random.random() < mutationRate:
            child[i] = not child[i]
    return child


def GeneticAlgorithm(clauses, numVars, populationSize, maxGenerations, mutationRate):
    population = [Generate(numVars) for _ in range(populationSize)]
    bestIndividual = None
    bestFitnessEver = 0
    fitnessHistory = [] #For tracking


    for generation in range(maxGenerations):
        fitnesses = [Fitness(ind, clauses) for ind in population]
        currentBestFitness = max(fitnesses)

        if currentBestFitness > bestFitnessEver:
            bestFitnessEver = currentBestFitness
            bestIndividual = population[fitnesses.index(currentBestFitness)]

            fitnessHistory.append(bestFitnessEver)

        print(f"Generation {generation} | Best fitness: {bestFitnessEver}")
        if bestFitnessEver == len(clauses):
            print("Solution found!")
            break

        weights = WeightedBy(population, fitnesses)
        populationNew = []
        for i in range(populationSize):
            parent1, parent2 = WeightedRandomChoices(population, weights, 2)
            child = Reproduce(parent1, parent2)

            #Mutate
            if random.random() < mutationRate:
                child = Mutate(child, mutationRate)


            populationNew.append(child)
        population = populationNew

    return bestIndividual, bestFitnessEver, fitnessHistory


clauses, maxVar = ReadFile("3SAT_100_100.txt")

startTime = time.time()
solution, bestFitness, fitnessHistory = GeneticAlgorithm(clauses, maxVar, 250, 5000, 0.05)
endTime = time.time()

print("\nSolution Found:", solution)
print("Time:", round(endTime - startTime, 4), "seconds")



# Graph
plt.plot(fitnessHistory)
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.title("Genetic Algorithme Curve")
plt.grid(True)
plt.show()
